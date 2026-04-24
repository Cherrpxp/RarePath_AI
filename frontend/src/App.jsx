import { useState, useEffect, Fragment } from 'react'
import { getDisease, predictDrugs, getHealth } from './api'
import RoadmapPanel from './components/RoadmapPanel'
import KnowledgeGraph from './components/KnowledgeGraph'
import './App.css'

const DISEASE_OPTIONS = [
  { id: 'ORPHA:848',   label: 'Beta-Thalassemia (ORPHA:848)' },
  { id: 'ORPHA:232',   label: 'Sickle Cell Disease (ORPHA:232)' },
  { id: 'ORPHA:98878', label: 'Hemophilia A (ORPHA:98878)' },
  { id: 'ORPHA:77259', label: 'Gaucher Disease Type I (ORPHA:77259)' },
  { id: 'ORPHA:324',   label: 'Fabry Disease (ORPHA:324)' },
  { id: 'ORPHA:905',   label: 'Wilson Disease (ORPHA:905)' },
  { id: 'ORPHA:716',   label: 'Phenylketonuria (ORPHA:716)' },
  { id: 'ORPHA:392',   label: 'G6PD Deficiency (ORPHA:392)' },
  { id: 'ORPHA:70',    label: 'Spinal Muscular Atrophy (ORPHA:70)' },
  { id: 'ORPHA:365',   label: 'Pompe Disease (ORPHA:365)' },
  { id: 'ORPHA:235',   label: 'Hereditary Hemochromatosis (ORPHA:235)' },
]

function ConfidenceBar({ value }) {
  const pct = Math.round(value * 100)
  // Clinical, restrained palette: emerald for high, amber for mid, rose for low
  const color =
    pct >= 90 ? 'var(--success)' :
    pct >= 60 ? 'var(--warning)' :
                'var(--danger)'
  return (
    <div className="bar-wrap">
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="bar-label">{pct}%</span>
    </div>
  )
}

function Badge({ children, variant }) {
  return <span className={`badge badge-${variant}`}>{children}</span>
}

// Small molecule icon — used in empty state
function MoleculeIcon() {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="6" r="2" />
      <circle cx="6"  cy="16" r="2" />
      <circle cx="18" cy="16" r="2" />
      <path d="M12 8v6M10.5 15l-3 0M13.5 15l3 0M11 8l-4 7M13 8l4 7" />
    </svg>
  )
}

export default function App() {
  const [diseaseId, setDiseaseId]     = useState('ORPHA:848')
  const [topK, setTopK]               = useState(15)
  const [loading, setLoading]         = useState(false)
  const [predictions, setPredictions] = useState(null)
  const [diseaseInfo, setDiseaseInfo] = useState(null)
  const [apiStatus, setApiStatus]     = useState('checking')
  const [error, setError]             = useState(null)
  const [roadmapDrug, setRoadmapDrug] = useState(null)
  const [roadmapIdx, setRoadmapIdx]   = useState(0)
  const [evidenceDrug, setEvidenceDrug] = useState(null)

  useEffect(() => {
    getHealth()
      .then(r => setApiStatus(r.data.model_ready ? 'ready' : 'no-model'))
      .catch(() => setApiStatus('offline'))
  }, [])

  const handlePredict = async () => {
    setLoading(true)
    setError(null)
    setPredictions(null)
    setDiseaseInfo(null)
    try {
      const orphaNum = diseaseId.replace('ORPHA:', '')
      const [predRes, diseaseRes] = await Promise.all([
        predictDrugs(diseaseId, topK),
        getDisease(orphaNum),
      ])
      setPredictions(predRes.data)
      setDiseaseInfo(diseaseRes.data)
      if (predRes.data.predictions?.length > 0) {
        setRoadmapIdx(0)
        setRoadmapDrug(predRes.data.predictions[0])
      }
    } catch (e) {
      setError(e.response?.data?.error || 'Cannot connect to API — is Flask running on port 5000?')
    } finally {
      setLoading(false)
    }
  }

  const statusLabel =
    apiStatus === 'ready'    ? 'Model Online'
  : apiStatus === 'offline'  ? 'API Offline'
  : apiStatus === 'no-model' ? 'Model Not Loaded'
  :                            'Connecting…'

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <div className="logo-mark" aria-hidden="true">R</div>
            <div className="logo-text">
              <h1>RarePath AI</h1>
              <p>Drug repurposing for rare diseases in Southeast Asia</p>
            </div>
          </div>
          <div className={`status-pill status-${apiStatus}`}>
            <span className="status-dot" />
            {statusLabel}
          </div>
        </div>
      </header>

      <main className="main">
        {/* Control Panel */}
        <section className="card control-card">
          <h2 className="section-title">Target Disease</h2>
          <div className="control-row">
            <div className="field">
              <label>Disease</label>
              <select value={diseaseId} onChange={e => setDiseaseId(e.target.value)}>
                {DISEASE_OPTIONS.map(o => (
                  <option key={o.id} value={o.id}>{o.label}</option>
                ))}
              </select>
            </div>
            <div className="field field-sm">
              <label>Top K</label>
              <input
                type="number" min={1} max={50} value={topK}
                onChange={e => setTopK(Number(e.target.value))}
              />
            </div>
            <button
              className="btn-predict"
              onClick={handlePredict}
              disabled={loading || apiStatus !== 'ready'}
            >
              {loading
                ? <><span className="spinner" />Analyzing…</>
                : 'Run Prediction'}
            </button>
          </div>
          {error && <p className="error-msg">{error}</p>}
        </section>

        {/* Disease Summary */}
        {diseaseInfo && (
          <section className="card">
            <h2 className="section-title">
              {diseaseInfo.name}
              <span className="orpha-badge">ORPHA:{diseaseInfo.orpha_id}</span>
            </h2>
            <div className="stats-row">
              <div className="stat"><span>{diseaseInfo.graph_stats?.Diseases}</span>Disease</div>
              <div className="stat"><span>{diseaseInfo.graph_stats?.Genes}</span>Genes</div>
              <div className="stat"><span>{diseaseInfo.graph_stats?.Drugs}</span>Drug Candidates</div>
              <div className="stat"><span>{diseaseInfo.graph_stats?.relationships}</span>Graph Edges</div>
            </div>
            <div className="gene-list">
              <p className="gene-list-label">Associated Genes</p>
              {diseaseInfo.genes.map(g => (
                <span key={g.symbol} className="gene-tag" title={g.name}>{g.symbol}</span>
              ))}
            </div>
          </section>
        )}

        {/* Knowledge Graph */}
        {predictions && (
          <KnowledgeGraph
            diseaseId={diseaseId}
            topK={Math.min(topK, 10)}
            selectedDrugId={roadmapDrug?.chembl_id}
            onDrugClick={(drug) => {
              const idx = predictions.predictions.findIndex(p => p.chembl_id === drug.chembl_id)
              if (idx >= 0) {
                setRoadmapIdx(idx)
                setRoadmapDrug(predictions.predictions[idx])
                setTimeout(() => {
                  document.getElementById('roadmap-anchor')
                    ?.scrollIntoView({ behavior: 'smooth', block: 'start' })
                }, 80)
              }
            }}
          />
        )}

        {/* Predictions Table */}
        {predictions && (
          <>
            <section className="card">
              <h2 className="section-title">
                Drug Repurposing Candidates
                <span className="subtitle-note">
                  {predictions.total_candidates} drugs evaluated · ranked by GNN confidence
                </span>
              </h2>
              <p className="table-hint">Click a row to generate its experimental roadmap</p>
              <table className="results-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Drug Name</th>
                    <th>ChEMBL ID</th>
                    <th>Confidence</th>
                    <th>Evidence</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {predictions.predictions.map((p, i) => {
                    const ev = p.evidence || {}
                    const tier = ev.tier || 4
                    const isEvOpen = evidenceDrug === p.chembl_id
                    return (
                      <Fragment key={p.chembl_id}>
                        <tr
                          className={[
                            p.known_treatment ? 'row-known' : '',
                            roadmapDrug?.chembl_id === p.chembl_id ? 'row-selected' : '',
                          ].filter(Boolean).join(' ')}
                          onClick={() => { setRoadmapIdx(i); setRoadmapDrug(p) }}
                        >
                          <td className="rank-cell">{p.rank}</td>
                          <td className="name-cell">{p.name}</td>
                          <td>
                            <a
                              href={`https://www.ebi.ac.uk/chembl/compound_report_card/${p.chembl_id}/`}
                              target="_blank" rel="noreferrer" className="chembl-link"
                              onClick={e => e.stopPropagation()}
                            >
                              {p.chembl_id}
                            </a>
                          </td>
                          <td className="bar-cell">
                            <ConfidenceBar value={p.confidence} />
                          </td>
                          <td>
                            <button
                              className={`ev-btn ${isEvOpen ? 'ev-btn-open' : ''}`}
                              onClick={e => {
                                e.stopPropagation()
                                setEvidenceDrug(isEvOpen ? null : p.chembl_id)
                              }}
                              title="Show evidence & references"
                            >
                              <span className={`tier-pip tier-${tier}`}>T{tier}</span>
                              {ev.papers?.length > 0
                                ? <span className="ref-ct">{ev.papers.length} refs</span>
                                : <span className="ref-ct">sources</span>}
                              <span className="ev-chevron">{isEvOpen ? '▲' : '▼'}</span>
                            </button>
                          </td>
                          <td>
                            {p.known_treatment
                              ? <Badge variant="known">Known</Badge>
                              : <Badge variant="candidate">Candidate</Badge>}
                          </td>
                        </tr>
                        {isEvOpen && (
                          <tr className="ev-detail-row">
                            <td colSpan={6}>
                              <div className="ev-panel">
                                <div className="ev-header">
                                  <span className={`tier-badge-lg tier-bg-${tier}`}>
                                    Tier {tier}
                                  </span>
                                  <span className="ev-tier-label">{ev.tier_label}</span>
                                </div>
                                <p className="ev-basis">{ev.score_basis}</p>

                                <div className="ev-row">
                                  <span className="ev-section-title">Data Sources</span>
                                  <div className="ev-chips">
                                    {(ev.sources || []).map(s => (
                                      <span key={s} className="ev-chip">{s}</span>
                                    ))}
                                  </div>
                                </div>

                                {ev.papers?.length > 0 && (
                                  <div className="ev-row">
                                    <span className="ev-section-title">Key References</span>
                                    <div className="ev-papers">
                                      {ev.papers.map(paper => (
                                        <a
                                          key={paper.pmid}
                                          href={`https://pubmed.ncbi.nlm.nih.gov/${paper.pmid}/`}
                                          target="_blank" rel="noreferrer"
                                          className="ev-paper-link"
                                          onClick={e => e.stopPropagation()}
                                        >
                                          <span className="ev-pmid">PMID {paper.pmid}</span>
                                          <span className="ev-paper-title">{paper.t}</span>
                                          <span className="ev-paper-meta">
                                            {paper.a} · {paper.j} {paper.y}
                                          </span>
                                        </a>
                                      ))}
                                    </div>
                                  </div>
                                )}
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    )
                  })}
                </tbody>
              </table>
            </section>

            {/* Roadmap panel */}
            <div id="roadmap-anchor" style={{ scrollMarginTop: 80 }}>
              {roadmapDrug && (
                <RoadmapPanel
                  drug={roadmapDrug}
                  diseaseName={diseaseInfo?.name || 'Thalassemia'}
                  onNextCandidate={() => {
                    const next = roadmapIdx + 1
                    if (next < predictions.predictions.length) {
                      setRoadmapIdx(next)
                      setRoadmapDrug(predictions.predictions[next])
                    }
                  }}
                />
              )}
            </div>

            {/* Method card */}
            <section className="card method-card">
              <h2 className="section-title">How It Works</h2>
              <div className="method-steps">
                <div className="step">
                  <div className="step-num">1</div>
                  <div>
                    <strong>Knowledge Graph</strong>
                    <p>Disease → Gene → Drug from Orphanet + ChEMBL, stored in Neo4j</p>
                  </div>
                </div>
                <div className="step-arrow">→</div>
                <div className="step">
                  <div className="step-num">2</div>
                  <div>
                    <strong>GNN Encoding</strong>
                    <p>Graph Convolutional Network learns embeddings via message passing</p>
                  </div>
                </div>
                <div className="step-arrow">→</div>
                <div className="step">
                  <div className="step-num">3</div>
                  <div>
                    <strong>Link Prediction</strong>
                    <p>Dot-product decoder scores each Drug–Disease pair as repurposing confidence</p>
                  </div>
                </div>
              </div>
            </section>
          </>
        )}

        {/* Empty state */}
        {!predictions && !loading && (
          <div className="empty-state">
            <div className="empty-icon"><MoleculeIcon /></div>
            <h3>Select a disease to begin</h3>
            <p>
              Our Graph Neural Network evaluates drug candidates against{' '}
              <strong>11 rare diseases</strong> using a{' '}
              <strong>Disease → Gene → Drug</strong> knowledge graph,
              surfacing known treatments and novel repurposing opportunities.
            </p>
          </div>
        )}
      </main>

      <footer className="footer">
        <span className="footer-brand">RarePath AI</span>
        <span className="footer-sep">·</span>
        SEA-CICSIC 2026
        <span className="footer-sep">·</span>
        Orphanet · ChEMBL · Neo4j · PyTorch Geometric
      </footer>
    </div>
  )
}
