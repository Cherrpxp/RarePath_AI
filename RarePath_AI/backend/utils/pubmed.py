"""
NCBI PubMed E-utilities integration — no API key required (max 3 req/sec)
"""

import time
import logging
import requests
from typing import List, Dict

logger = logging.getLogger(__name__)

ESEARCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

_session = requests.Session()
_session.headers.update({'User-Agent': 'RarePath-AI/1.0 (SEA-CICSIC 2026; research)'})


def fetch_papers(drug_name: str, disease_name: str,
                 phase_keyword: str, n: int = 3) -> List[Dict]:
    """
    Search PubMed for papers about drug + disease + phase.
    Falls back to a broader query if the strict search returns nothing.
    """
    for query in [
        f'"{drug_name}" "{disease_name}" {phase_keyword}',
        f'{drug_name} {disease_name} {phase_keyword}',
        f'{drug_name} {disease_name}',
    ]:
        pmids = _search_pmids(query, n)
        if pmids:
            break
    else:
        return []

    time.sleep(0.35)   # respect NCBI 3 req/sec limit
    return _fetch_summaries(pmids)


def _search_pmids(query: str, n: int) -> List[str]:
    try:
        r = _session.get(ESEARCH, params={
            'db': 'pubmed', 'term': query,
            'retmax': n, 'retmode': 'json', 'sort': 'relevance',
        }, timeout=10)
        r.raise_for_status()
        return r.json().get('esearchresult', {}).get('idlist', [])
    except Exception as e:
        logger.warning(f"PubMed esearch failed ({query!r}): {e}")
        return []


def _fetch_summaries(pmids: List[str]) -> List[Dict]:
    try:
        r = _session.get(ESUMMARY, params={
            'db': 'pubmed', 'id': ','.join(pmids), 'retmode': 'json',
        }, timeout=10)
        r.raise_for_status()
        result = r.json().get('result', {})

        papers = []
        for pmid in pmids:
            d = result.get(pmid, {})
            if not d or d.get('error'):
                continue
            authors = d.get('authors', [])
            author_str = ', '.join(a.get('name', '') for a in authors[:3])
            if len(authors) > 3:
                author_str += ' et al.'
            papers.append({
                'title':      d.get('title', '').rstrip('.'),
                'authors':    author_str,
                'year':       d.get('pubdate', '')[:4],
                'journal':    d.get('source', ''),
                'pubmed_id':  pmid,
                'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })
        return papers
    except Exception as e:
        logger.warning(f"PubMed esummary failed: {e}")
        return []
