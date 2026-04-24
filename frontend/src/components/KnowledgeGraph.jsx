import { useEffect, useRef, useState, useCallback, useMemo } from 'react'
import ForceGraph2D from 'react-force-graph-2d'
import { getGraph } from '../api'

// clinical palette — same tokens as rest of app
const NODE_COLOR = {
  disease: '#0f2942',   // navy primary
  gene:    '#0d9488',   // teal accent
  drug:    '#d97706',   // amber-600 candidate
  known:   '#059669',   // emerald-600 known treatment
}

const LINK_COLOR = {
  associated_with: 'rgba(15, 41, 66, 0.22)',
  targets:         'rgba(13, 148, 136, 0.32)',
}

const nodeFill = (n) =>
  n.type === 'disease' ? NODE_COLOR.disease
: n.type === 'gene'    ? NODE_COLOR.gene
: n.known              ? NODE_COLOR.known
:                        NODE_COLOR.drug

const nodeRadius = (n) =>
  n.type === 'disease' ? 14
: n.type === 'gene'    ? 7
:                        6 + (n.confidence || 0) * 6   // drug size by confidence

export default function KnowledgeGraph({ diseaseId, topK, onDrugClick, selectedDrugId }) {
  const [data, setData]   = useState({ nodes: [], links: [] })
  const [hoverNode, setHoverNode] = useState(null)
  const [dims, setDims]   = useState({ w: 800, h: 460 })
  const wrapRef = useRef(null)
  const fgRef   = useRef(null)

  // fetch subgraph
  useEffect(() => {
    if (!diseaseId) return
    getGraph(diseaseId, topK).then(r => setData(r.data))
  }, [diseaseId, topK])

  // responsive width
  useEffect(() => {
    if (!wrapRef.current) return
    const ro = new ResizeObserver(entries => {
      for (const e of entries) {
        setDims(d => ({ ...d, w: Math.max(320, e.contentRect.width) }))
      }
    })
    ro.observe(wrapRef.current)
    return () => ro.disconnect()
  }, [])

  // center + fit on data change
  useEffect(() => {
    if (!fgRef.current || data.nodes.length === 0) return
    const t = setTimeout(() => fgRef.current?.zoomToFit(400, 40), 300)
    return () => clearTimeout(t)
  }, [data])

  // highlighted neighborhood on hover
  const { hiNodes, hiLinks } = useMemo(() => {
    if (!hoverNode) return { hiNodes: new Set(), hiLinks: new Set() }
    const ns = new Set([hoverNode.id])
    const ls = new Set()
    data.links.forEach(l => {
      const sId = typeof l.source === 'object' ? l.source.id : l.source
      const tId = typeof l.target === 'object' ? l.target.id : l.target
      if (sId === hoverNode.id || tId === hoverNode.id) {
        ls.add(l)
        ns.add(sId); ns.add(tId)
      }
    })
    return { hiNodes: ns, hiLinks: ls }
  }, [hoverNode, data.links])

  const paintNode = useCallback((node, ctx, globalScale) => {
    const isSelected = selectedDrugId && node.chemblId === selectedDrugId
    const r = nodeRadius(node) * (isSelected ? 1.35 : 1)
    const dimmed = hoverNode && !hiNodes.has(node.id)
    ctx.globalAlpha = dimmed ? 0.25 : 1

    // selected halo ring (outside the fill)
    if (isSelected) {
      ctx.beginPath()
      ctx.arc(node.x, node.y, r + 5 / globalScale, 0, 2 * Math.PI)
      ctx.lineWidth = 3 / globalScale
      ctx.strokeStyle = '#0d9488'
      ctx.stroke()
    }

    // node circle
    ctx.beginPath()
    ctx.arc(node.x, node.y, r, 0, 2 * Math.PI)
    ctx.fillStyle = nodeFill(node)
    ctx.fill()

    // ring for disease, hovered, or selected node
    if (node.type === 'disease' || hoverNode?.id === node.id || isSelected) {
      ctx.lineWidth = 2 / globalScale
      ctx.strokeStyle = '#ffffff'
      ctx.stroke()
    }

    // label
    const fontSize = node.type === 'disease' ? 13 : isSelected ? 12 : 11
    const fontWeight = node.type === 'disease' || isSelected ? '600 ' : ''
    ctx.font = `${fontWeight}${fontSize / globalScale}px Inter, system-ui, sans-serif`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'top'
    ctx.fillStyle = isSelected ? '#0d9488' : node.type === 'disease' ? '#0f2942' : '#334155'
    ctx.fillText(node.label, node.x, node.y + r + 2 / globalScale)

    ctx.globalAlpha = 1
  }, [hoverNode, hiNodes, selectedDrugId])

  const paintLink = useCallback((link, ctx) => {
    const dimmed = hoverNode && !hiLinks.has(link)
    ctx.globalAlpha = dimmed ? 0.12 : 1
    ctx.strokeStyle = LINK_COLOR[link.type] || 'rgba(0,0,0,0.15)'
    ctx.lineWidth = hiLinks.has(link) ? 1.8 : 1
    ctx.beginPath()
    ctx.moveTo(link.source.x, link.source.y)
    ctx.lineTo(link.target.x, link.target.y)
    ctx.stroke()
    ctx.globalAlpha = 1
  }, [hoverNode, hiLinks])

  const handleNodeClick = useCallback((node) => {
    if (node.type === 'drug' && onDrugClick) {
      onDrugClick({
        name: node.label,
        chembl_id: node.chemblId,
        confidence: node.confidence,
        known_treatment: node.known,
      })
    }
  }, [onDrugClick])

  if (data.nodes.length === 0) return null

  const diseaseCount = 1
  const geneCount    = data.nodes.filter(n => n.type === 'gene').length
  const drugCount    = data.nodes.filter(n => n.type === 'drug').length

  return (
    <section className="card kg-card">
      <div className="kg-header">
        <h2 className="section-title">
          Knowledge Graph
          <span className="subtitle-note">
            interactive · hover to trace paths · click drug nodes to open
          </span>
        </h2>
        <div className="kg-legend">
          <span className="kg-legend-item"><i style={{ background: NODE_COLOR.disease }} />Disease</span>
          <span className="kg-legend-item"><i style={{ background: NODE_COLOR.gene }} />Gene</span>
          <span className="kg-legend-item"><i style={{ background: NODE_COLOR.known }} />Known drug</span>
          <span className="kg-legend-item"><i style={{ background: NODE_COLOR.drug }} />Candidate</span>
        </div>
      </div>

      <div ref={wrapRef} className="kg-canvas">
        <ForceGraph2D
          ref={fgRef}
          graphData={data}
          width={dims.w}
          height={dims.h}
          backgroundColor="#f8fafc"
          cooldownTicks={120}
          d3AlphaDecay={0.02}
          d3VelocityDecay={0.3}
          linkDirectionalParticles={0}
          nodeRelSize={4}
          nodeCanvasObject={paintNode}
          linkCanvasObject={paintLink}
          linkCanvasObjectMode={() => 'replace'}
          onNodeHover={setHoverNode}
          onNodeClick={handleNodeClick}
          enableZoomInteraction
          enablePanInteraction
        />
      </div>

      <div className="kg-stats">
        <span>{diseaseCount} disease</span>
        <span>·</span>
        <span>{geneCount} genes</span>
        <span>·</span>
        <span>{drugCount} drug candidates</span>
        <span>·</span>
        <span>{data.links.length} edges</span>
      </div>
    </section>
  )
}
