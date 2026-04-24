"""
RarePath AI - Data Fetching Module
Fetch Thalassemia data from Orphanet API and related sources
"""

import os
import json
import logging
import requests
from datetime import datetime
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OrphanetDataFetcher:
    """Fetch rare disease data from Orphadata (Orphanet's open data portal)"""

    # en_product6.xml = Rare diseases + genetic determinants (gene-disease associations)
    ORPHADATA_XML_URL = "https://www.orphadata.com/data/xml/en_product6.xml"

    def __init__(self, output_dir: str = "./data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'RarePath-AI/1.0 (SEA-CICSIC 2026; research use)'
        })
        self._xml_cache_path = os.path.join(output_dir, "orphadata_product6.xml")

    def _download_or_load_xml(self) -> Optional[ET.Element]:
        """Download Orphadata XML once and cache locally to avoid repeated large downloads"""
        if os.path.exists(self._xml_cache_path):
            logger.info(f"Loading cached Orphadata XML from {self._xml_cache_path}")
            try:
                tree = ET.parse(self._xml_cache_path)
                return tree.getroot()
            except ET.ParseError:
                logger.warning("Cached XML corrupted — re-downloading...")

        logger.info("Downloading Orphadata gene-disease associations (~50MB, one-time)...")
        try:
            response = self.session.get(self.ORPHADATA_XML_URL, timeout=120, stream=True)
            response.raise_for_status()

            with open(self._xml_cache_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            logger.info(f"Cached to {self._xml_cache_path}")
            tree = ET.parse(self._xml_cache_path)
            return tree.getroot()

        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to download Orphadata XML: {e}")
            return None

    def fetch_disease_by_orpha_id(self, orpha_id: str) -> Optional[Dict]:
        """
        Fetch disease information by ORPHA ID.
        NOTE: en_product6.xml only contains specific disorders, not group-level entries.
        e.g. ORPHA:848 (Beta-thalassemia group) is absent; use fetch_diseases_by_name() instead.
        """
        logger.info(f"Fetching data for ORPHA:{orpha_id}")
        root = self._download_or_load_xml()
        if root is None:
            return None
        return self._parse_disease_from_xml(root, orpha_id)

    def fetch_diseases_by_name(self, name_query: str) -> List[Dict]:
        """
        Search disorders by name substring (case-insensitive).
        Use this for group-level diseases like Thalassemia where the parent
        ORPHA code is not present in en_product6 gene-association data.
        Returns all matching specific disorders with their gene associations.
        """
        root = self._download_or_load_xml()
        if root is None:
            return []

        results = []
        query_lower = name_query.lower()
        for disorder in root.findall('.//Disorder'):
            name_elem = disorder.find('Name')
            if name_elem is None:
                continue
            name_text = name_elem.text or ''
            if query_lower in name_text.lower():
                info = self._extract_disorder_info(disorder)
                results.append(info)

        logger.info(f"Found {len(results)} disorders matching '{name_query}'")
        return results

    def _parse_disease_from_xml(self, root: ET.Element, orpha_id: str) -> Optional[Dict]:
        """Find disorder in Orphadata en_product6 XML by OrphaCode"""
        for disorder in root.findall('.//Disorder'):
            code_elem = disorder.find('OrphaCode')
            if code_elem is not None and code_elem.text == orpha_id:
                return self._extract_disorder_info(disorder)

        logger.warning(f"ORPHA:{orpha_id} not found in Orphadata XML (may be a group-level entry)")
        return None

    def _extract_disorder_info(self, disorder: ET.Element) -> Dict:
        """
        Extract disease + gene association data from en_product6 XML structure.

        Actual Orphadata XML structure (en_product6):
          <Disorder>
            <OrphaCode>848</OrphaCode>
            <Name lang="en">Thalassemia</Name>
            <DisorderType><Name lang="en">Disease</Name></DisorderType>
            <DisorderGeneAssociationList count="N">
              <DisorderGeneAssociation>
                <Gene>
                  <OrphaCode>...</OrphaCode>
                  <Name lang="en">...</Name>
                  <Symbol>HBB</Symbol>
                  <ExternalReferenceList>
                    <ExternalReference>
                      <Source>HGNC</Source>
                      <Reference>4827</Reference>
                    </ExternalReference>
                  </ExternalReferenceList>
                </Gene>
                <DisorderGeneAssociationType>
                  <Name lang="en">Disease-causing germline mutation(s) in</Name>
                </DisorderGeneAssociationType>
                <DisorderGeneAssociationStatus>
                  <Name lang="en">Validated</Name>
                </DisorderGeneAssociationStatus>
              </DisorderGeneAssociation>
            </DisorderGeneAssociationList>
          </Disorder>
        """
        name_elem = disorder.find('Name')
        info = {
            'orpha_id': disorder.findtext('OrphaCode', 'N/A'),
            'name': name_elem.text if name_elem is not None else 'N/A',
            'disorder_type': disorder.findtext('.//DisorderType/Name', 'N/A'),
            'fetch_date': datetime.now().isoformat(),
            'genes': []
        }

        gene_assoc_list = disorder.find('DisorderGeneAssociationList')
        if gene_assoc_list is not None:
            for assoc in gene_assoc_list.findall('DisorderGeneAssociation'):
                gene_elem = assoc.find('Gene')
                if gene_elem is None:
                    continue

                gene_name_elem = gene_elem.find('Name')
                gene_info = {
                    'symbol': gene_elem.findtext('Symbol', 'N/A'),
                    'name': gene_name_elem.text if gene_name_elem is not None else 'N/A',
                    'orpha_code': gene_elem.findtext('OrphaCode', 'N/A'),
                    'association_type': assoc.findtext('.//DisorderGeneAssociationType/Name', 'N/A'),
                    'status': assoc.findtext('.//DisorderGeneAssociationStatus/Name', 'N/A'),
                    'external_refs': {}
                }

                # Extract cross-references (HGNC, OMIM, Ensembl, etc.)
                for ext_ref in gene_elem.findall('.//ExternalReference'):
                    source = ext_ref.findtext('Source', '')
                    ref = ext_ref.findtext('Reference', '')
                    if source and ref:
                        gene_info['external_refs'][source] = ref

                info['genes'].append(gene_info)

        logger.info(f"Found {len(info['genes'])} gene associations for {info['name']}")
        return info

    def fetch_thalassemia_data(self, orpha_id: str = "848") -> Dict:
        """
        Fetch all Thalassemia-related data.
        ORPHA:848 is a group-level entry not present in en_product6, so we search
        by name and aggregate gene associations across all thalassemia subtypes.
        """
        logger.info("=" * 60)
        logger.info("RarePath AI - Thalassemia Data Fetching")
        logger.info("=" * 60)

        result = {
            'timestamp': datetime.now().isoformat(),
            'disease_id': f"ORPHA:{orpha_id}",
            'data': {}
        }

        # Search all thalassemia subtypes (ORPHA:848 group is absent from en_product6)
        subtypes = self.fetch_diseases_by_name("thalassemia")
        if not subtypes:
            logger.error("No thalassemia entries found in Orphadata XML")
            return result

        # Aggregate all unique genes across subtypes
        seen_symbols: set = set()
        aggregated_genes: List[Dict] = []
        for subtype in subtypes:
            for gene in subtype.get('genes', []):
                sym = gene.get('symbol', 'N/A')
                if sym not in seen_symbols and sym != 'N/A':
                    seen_symbols.add(sym)
                    gene['found_in'] = subtype['name']
                    aggregated_genes.append(gene)

        aggregated = {
            'orpha_id': orpha_id,
            'name': 'Thalassemia (aggregated from all subtypes)',
            'subtypes': [{'orpha_id': s['orpha_id'], 'name': s['name']} for s in subtypes],
            'genes': aggregated_genes,
            'fetch_date': datetime.now().isoformat()
        }

        result['data']['orphanet'] = aggregated
        logger.info(f"Subtypes found : {len(subtypes)}")
        logger.info(f"Unique genes   : {len(aggregated_genes)}")
        return result

    def save_data(self, data: Dict, filename: str = "thalassemia_data.json") -> str:
        filepath = os.path.join(self.output_dir, filename)
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved to {filepath}")
            return filepath
        except IOError as e:
            logger.error(f"Failed to save: {e}")
            return ""

    def load_data(self, filename: str = "thalassemia_data.json") -> Optional[Dict]:
        filepath = os.path.join(self.output_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (IOError, json.JSONDecodeError) as e:
            logger.error(f"Failed to load: {e}")
            return None


class DrugBankDataFetcher:
    """
    Load DrugBank full database XML.
    Requires academic/research license from drugbank.ca — download manually.
    """

    DRUGBANK_NS = {'db': 'http://www.drugbank.ca'}

    def __init__(self, output_dir: str = "./data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def load_local_xml(self, xml_path: str) -> Dict:
        """
        Parse DrugBank full_database.xml.
        Download from: https://go.drugbank.com/releases/latest (requires login)
        """
        logger.info(f"Parsing DrugBank XML: {xml_path}")
        ns = self.DRUGBANK_NS

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except (ET.ParseError, FileNotFoundError) as e:
            logger.error(f"Failed to load DrugBank XML: {e}")
            return {}

        drugs = []
        for drug in root.findall('db:drug', ns):
            drug_id_elem = drug.find('.//db:drugbank-id[@primary="true"]', ns)
            name_elem = drug.find('db:name', ns)
            if drug_id_elem is None or name_elem is None:
                continue

            drug_info = {
                'drugbank_id': drug_id_elem.text,
                'name': name_elem.text,
                'targets': []
            }

            for target in drug.findall('.//db:target', ns):
                gene_name_elem = target.find('.//db:gene-name', ns)
                if gene_name_elem is not None and gene_name_elem.text:
                    drug_info['targets'].append(gene_name_elem.text)

            drugs.append(drug_info)

        logger.info(f"Loaded {len(drugs)} drugs from DrugBank")
        return {'drugs': drugs, 'count': len(drugs)}

    def filter_drugs_by_targets(self, drugbank_data: Dict, gene_symbols: List[str]) -> List[Dict]:
        """Return drugs that target any of the given gene symbols"""
        target_set = set(g.upper() for g in gene_symbols)
        matches = []
        for drug in drugbank_data.get('drugs', []):
            drug_targets = set(t.upper() for t in drug.get('targets', []))
            if drug_targets & target_set:
                matches.append(drug)
        logger.info(f"Found {len(matches)} drugs targeting Thalassemia-associated genes")
        return matches


class UniProtDataFetcher:
    """Fetch protein data from UniProt REST API"""

    SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

    def __init__(self, output_dir: str = "./data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({'Accept': 'application/json'})

    def fetch_gene_proteins(self, gene_symbol: str, organism_id: str = "9606") -> Optional[List[Dict]]:
        """
        Fetch reviewed (Swiss-Prot) proteins for a gene in a given organism.
        Default organism 9606 = Homo sapiens.
        """
        try:
            logger.info(f"UniProt: fetching proteins for gene {gene_symbol}")
            params = {
                'query': f'gene_exact:{gene_symbol} AND organism_id:{organism_id} AND reviewed:true',
                'format': 'json',
                'fields': 'accession,gene_names,protein_name,cc_function,go_p',
                'size': 5
            }

            response = self.session.get(self.SEARCH_URL, params=params, timeout=15)
            response.raise_for_status()

            results = response.json().get('results', [])
            proteins = []
            for p in results:
                rec_name = (
                    p.get('proteinDescription', {})
                     .get('recommendedName', {})
                     .get('fullName', {})
                     .get('value', '')
                )
                function_texts = []
                for comment in p.get('comments', []):
                    if comment.get('commentType') == 'FUNCTION':
                        for text in comment.get('texts', []):
                            function_texts.append(text.get('value', ''))

                proteins.append({
                    'accession': p.get('primaryAccession', ''),
                    'protein_name': rec_name,
                    'gene': gene_symbol,
                    'function': function_texts[0] if function_texts else ''
                })

            logger.info(f"Found {len(proteins)} reviewed proteins for {gene_symbol}")
            return proteins

        except requests.exceptions.RequestException as e:
            logger.error(f"UniProt fetch failed for {gene_symbol}: {e}")
            return None

    def fetch_proteins_for_genes(self, gene_symbols: List[str]) -> Dict[str, List[Dict]]:
        """Batch-fetch UniProt proteins for a list of gene symbols"""
        results = {}
        for symbol in gene_symbols:
            if symbol == 'N/A':
                continue
            proteins = self.fetch_gene_proteins(symbol)
            if proteins:
                results[symbol] = proteins
        return results


class ChEMBLDataFetcher:
    """Fetch drug-target data from ChEMBL — free public API, no key required"""

    BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"

    def __init__(self, output_dir: str = "./data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({'Accept': 'application/json'})

    def get_target_id_for_gene(self, gene_symbol: str) -> Optional[str]:
        """Find the ChEMBL target ID for a human gene (single protein targets only)"""
        try:
            params = {
                'target_synonym': gene_symbol,
                'organism': 'Homo sapiens',
                'target_type': 'SINGLE PROTEIN',
                'format': 'json',
                'limit': 10,
            }
            r = self.session.get(f"{self.BASE_URL}/target", params=params, timeout=15)
            r.raise_for_status()
            targets = r.json().get('targets', [])

            # Prefer exact symbol match in component synonyms
            for t in targets:
                for comp in t.get('target_components', []):
                    for syn in comp.get('target_component_synonyms', []):
                        if syn.get('component_synonym', '').upper() == gene_symbol.upper():
                            return t['target_chembl_id']
            return targets[0]['target_chembl_id'] if targets else None

        except Exception as e:
            logger.error(f"ChEMBL target lookup failed for {gene_symbol}: {e}")
            return None

    def get_drugs_for_target(self, target_chembl_id: str, gene_symbol: str) -> List[Dict]:
        """
        Get drugs for a ChEMBL target using two sources:
        1. mechanism endpoint — approved drugs with known MoA
        2. activity endpoint  — bioactive compounds (pChEMBL >= 6, ~IC50 < 1 uM)
        """
        drugs: List[Dict] = []
        seen: set = set()

        # Source 1: approved drugs via mechanism
        try:
            r = self.session.get(
                f"{self.BASE_URL}/mechanism",
                params={'target_chembl_id': target_chembl_id, 'format': 'json', 'limit': 50},
                timeout=15,
            )
            r.raise_for_status()
            for mech in r.json().get('mechanisms', []):
                mol_id = mech.get('molecule_chembl_id')
                if mol_id and mol_id not in seen:
                    seen.add(mol_id)
                    name = self._get_molecule_name(mol_id)
                    drugs.append({
                        'chembl_id': mol_id,
                        'name': name or mol_id,
                        'target_gene': gene_symbol,
                        'action_type': mech.get('action_type', 'UNKNOWN'),
                        'source': 'mechanism',
                    })
        except Exception as e:
            logger.warning(f"Mechanism lookup failed for {target_chembl_id}: {e}")

        # Source 2: bioactive compounds via activity (binding assays, pChEMBL >= 6)
        try:
            r = self.session.get(
                f"{self.BASE_URL}/activity",
                params={
                    'target_chembl_id': target_chembl_id,
                    'pchembl_value__gte': 6,
                    'assay_type': 'B',
                    'format': 'json',
                    'limit': 30,
                },
                timeout=20,
            )
            r.raise_for_status()
            for act in r.json().get('activities', []):
                mol_id = act.get('molecule_chembl_id')
                if mol_id and mol_id not in seen:
                    seen.add(mol_id)
                    name = act.get('molecule_pref_name') or self._get_molecule_name(mol_id) or mol_id
                    drugs.append({
                        'chembl_id': mol_id,
                        'name': name,
                        'target_gene': gene_symbol,
                        'action_type': 'INHIBITOR',
                        'source': 'activity',
                    })
        except Exception as e:
            logger.warning(f"Activity lookup failed for {target_chembl_id}: {e}")

        logger.info(f"  {gene_symbol}: {len(drugs)} drugs (target {target_chembl_id})")
        return drugs

    def _get_molecule_name(self, chembl_id: str) -> Optional[str]:
        try:
            r = self.session.get(
                f"{self.BASE_URL}/molecule/{chembl_id}",
                params={'format': 'json'},
                timeout=10,
            )
            r.raise_for_status()
            data = r.json()
            return data.get('pref_name') or (data.get('molecule_synonyms') or [{}])[0].get('molecule_synonym')
        except Exception:
            return None

    def fetch_drugs_for_genes(self, gene_symbols: List[str]) -> List[Dict]:
        """Fetch all unique drugs targeting any of the given genes"""
        all_drugs: List[Dict] = []
        seen: set = set()

        for gene in gene_symbols:
            logger.info(f"ChEMBL: querying target for {gene}...")
            target_id = self.get_target_id_for_gene(gene)
            if not target_id:
                logger.warning(f"  No ChEMBL target found for {gene}")
                continue
            for drug in self.get_drugs_for_target(target_id, gene):
                if drug['chembl_id'] not in seen:
                    seen.add(drug['chembl_id'])
                    all_drugs.append(drug)

        logger.info(f"ChEMBL total unique drugs: {len(all_drugs)}")
        return all_drugs


def main():
    """
    Full pipeline:
      1. Orphanet → disease info + gene associations (ORPHA:848)
      2. UniProt  → protein data for each associated gene
      3. Save combined JSON → ready for knowledge_graph.py
    """
    orphanet_fetcher = OrphanetDataFetcher(output_dir="../data/raw")
    uniprot_fetcher = UniProtDataFetcher(output_dir="../data/raw")

    # Step 1: Thalassemia from Orphanet
    thalassemia_data = orphanet_fetcher.fetch_thalassemia_data(orpha_id="848")

    # Step 2: UniProt proteins for associated genes
    disease_info = thalassemia_data.get('data', {}).get('orphanet', {})
    genes = disease_info.get('genes', [])
    gene_symbols = [g['symbol'] for g in genes if g.get('symbol') not in ('N/A', '')]

    if gene_symbols:
        logger.info(f"Fetching UniProt data for {len(gene_symbols)} genes...")
        # Limit to first 10 for speed during development; remove cap for full run
        protein_data = uniprot_fetcher.fetch_proteins_for_genes(gene_symbols[:10])
        thalassemia_data['data']['uniprot'] = protein_data
        logger.info(f"UniProt returned proteins for {len(protein_data)} genes")

    # Step 3: Save
    orphanet_fetcher.save_data(thalassemia_data, "thalassemia_orphanet.json")

    # Display summary
    subtypes = disease_info.get('subtypes', [])
    print(f"\n{'='*60}")
    print(f"Disease : {disease_info.get('name')}")
    print(f"ORPHA ID: ORPHA:{disease_info.get('orpha_id')}")
    print(f"Subtypes: {len(subtypes)}")
    for s in subtypes[:5]:
        print(f"  - ORPHA:{s['orpha_id']} | {s['name']}")
    if len(subtypes) > 5:
        print(f"  ... and {len(subtypes) - 5} more")
    print(f"\nUnique Genes: {len(genes)}")
    for gene in genes[:8]:
        print(f"  - {gene.get('symbol'):10s} | {gene.get('name', '')[:35]} | from: {gene.get('found_in','')[:30]}")
    if len(genes) > 8:
        print(f"  ... and {len(genes) - 8} more")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
