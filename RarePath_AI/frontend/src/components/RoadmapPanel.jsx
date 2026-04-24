import { useState, useEffect } from 'react'
import axios from 'axios'

const PHASE_COLOR  = { 1: '#38bdf8', 2: '#a78bfa', 3: '#34d399', 4: '#fb923c' }
const PHASE_ICON   = { 1: '💻', 2: '🧪', 3: '🐭', 4: '🏥' }
const PHASE_BG     = { 1: '#38bdf808', 2: '#a78bfa08', 3: '#34d39908', 4: '#fb923c08' }

function PaperCard({ paper }) {
  return (
    <a href={paper.pubmed_url} target="_blank" rel="noreferrer" className="paper-card">
      <span className="paper-pmid">PMID {paper.pubmed_id}</span>
      <span className="paper-title">{paper.title}</span>
      <span className="paper-meta">
        {paper.authors}{paper.authors && ' · '}{paper.journal}{paper.journal && ' · '}{paper.year}
      </span>
    </a>
  )
}

function PhaseBlock({ phase, defaultOpen }) {
  const [open, setOpen] = useState(defaultOpen)
  const color = PHASE_COLOR[phase.id]
  const bg    = PHASE_BG[phase.id]

  return (
    <div className="phase-block" style={{ '--pc': color }}>
      <button className="phase-header" onClick={() => setOpen(o => !o)}>
        <span className="phase-icon-wrap" style={{ background: color + '22', color }}>
          {PHASE_ICON[phase.id]}
        </span>
        <span className="phase-name">{phase.name}</span>
        <span className="phase-duration">{phase.duration}</span>
        <span className="phase-chevron" style={{ color }}>{open ? '▲' : '▼'}</span>
      </button>

      {open && (
        <div className="phase-body" style={{ background: bg }}>

          {/* Warning box */}
          {phase.warnings?.length > 0 && (
            <div className="warn-box">
              <span className="warn-icon">⚠</span>
              <div>
                <strong>Safety / Toxicity Flags</strong>
                <ul className="warn-list">
                  {phase.warnings.map((w, i) => <li key={i}>{w}</li>)}
                </ul>
              </div>
            </div>
          )}

          {/* Experiments + Metrics */}
          <div className="phase-grid">
            <div className="phase-col">
              <h4 className="col-title" style={{ color }}>Experiments</h4>
              <ul className="phase-list">
                {phase.experiments.map((e, i) => (
                  <li key={i}><span className="list-dot" style={{ background: color }} />{e}</li>
                ))}
              </ul>
            </div>
            <div className="phase-col">
              <h4 className="col-title" style={{ color }}>Success Metrics</h4>
              <ul className="phase-list">
                {phase.metrics.map((m, i) => (
                  <li key={i}><span className="list-dot" style={{ background: color }} />{m}</li>
                ))}
              </ul>
            </div>
          </div>

          {/* Outcome */}
          <div className="outcome-box" style={{ borderColor: color + '44', background: color + '0d' }}>
            <strong style={{ color }}>Expected Outcome: </strong>{phase.outcome}
          </div>

          {/* Papers */}
          {phase.papers?.length > 0 && (
            <div className="papers-section">
              <h4 className="col-title" style={{ color }}>Supporting Literature (PubMed)</h4>
              <div className="papers-grid">
                {phase.papers.map(p => <PaperCard key={p.pubmed_id} paper={p} />)}
              </div>
            </div>
          )}
          {phase.papers?.length === 0 && (
            <p className="no-papers">No PubMed results for this query combination.</p>
          )}
        </div>
      )}
    </div>
  )
}

export default function RoadmapPanel({ drug, diseaseName, onNextCandidate }) {
  const [roadmap, setRoadmap] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState(null)

  useEffect(() => {
    if (!drug) return
    setRoadmap(null)
    setLoading(true)
    setError(null)
    axios.post('http://localhost:5000/api/roadmap', {
      drug_name:        drug.name,
      disease_name:     diseaseName,
      confidence_score: drug.confidence,
    })
      .then(r => setRoadmap(r.data))
      .catch(e => setError(e.response?.data?.error || 'Roadmap generation failed'))
      .finally(() => setLoading(false))
  }, [drug?.name, diseaseName])

  if (loading) return (
    <section className="card roadmap-loading">
      <span className="spinner" />
      <span>Generating experimental roadmap + fetching PubMed papers…</span>
    </section>
  )

  if (error) return (
    <section className="card"><p className="error-msg">{error}</p></section>
  )

  if (!roadmap) return null

  const p = roadmap.drug_profile

  return (
    <section className="card roadmap-card">
      {/* Header */}
      <div className="roadmap-top">
        <div>
          <h2 className="section-title">
            Experimental Roadmap
            <span className="orpha-badge">{roadmap.drug_name}</span>
            <span className="conf-badge">GNN {(roadmap.confidence_score * 100).toFixed(1)}%</span>
          </h2>
          <p className="mechanism-text">{p.mechanism}</p>
        </div>
        {onNextCandidate && (
          <button className="btn-next" onClick={onNextCandidate}>
            Next candidate →
          </button>
        )}
      </div>

      {/* Drug profile strip */}
      <div className="profile-strip">
        {[
          ['MW', p.mw ? `${p.mw} g/mol` : 'N/A'],
          ['Oral BA', p.bioavailability],
          ['Half-life', p.halflife],
          ['Side effects', p.side_effects?.slice(0, 3).join(', ')],
        ].map(([k, v]) => (
          <div key={k} className="profile-chip">
            <span className="chip-key">{k}</span>
            <span className="chip-val">{v || 'N/A'}</span>
          </div>
        ))}
      </div>

      {/* 4 phase accordions */}
      <div className="phases-list">
        {roadmap.phases.map(phase => (
          <PhaseBlock key={phase.id} phase={phase} defaultOpen={phase.id === 1} />
        ))}
      </div>
    </section>
  )
}
