// The right-hand pane. NOT a real PDF viewer — we only have parsed text
// chunks, not scanned pages. Tabs = one per unique cited chunk in the
// currently-active answer; each tab shows that chunk's raw content
// (Chunk.content) with the citation's quote highlighted.
import { useEffect, useRef } from 'react'
import ContentBlocks from './ContentBlocks'

function SourceViewer({ activeCitations, onSelectChunk }) {
  const containerRef = useRef(null)
  const citations = activeCitations?.citations || []
  const retrievedContexts = activeCitations?.retrievedContexts || []
  const activeChunkId = activeCitations?.activeChunkId

  const seen = new Set()
  const tabs = citations.filter((c) => {
    if (seen.has(c.chunk_id)) return false
    seen.add(c.chunk_id)
    return true
  })

  const activeCitation = tabs.find((c) => c.chunk_id === activeChunkId) || tabs[0]
  const activeChunk = retrievedContexts.find(
    (rc) => rc.chunk.chunk_id === activeCitation?.chunk_id
  )?.chunk

  // Scroll the highlighted quote into view + flash it, every time the active
  // citation changes (new click, or switching tabs).
  useEffect(() => {
    if (!containerRef.current) return
    const mark = containerRef.current.querySelector('mark.hl')
    if (!mark) return
    mark.scrollIntoView({ behavior: 'smooth', block: 'center' })
    mark.classList.add('flash')
    const t = setTimeout(() => mark.classList.remove('flash'), 1100)
    return () => clearTimeout(t)
  }, [activeCitation?.chunk_id])

  if (tabs.length === 0) {
    return (
      <aside className="sourceviewer">
        <div className="sv-empty">
          <div className="glyph">&sect;</div>
          <p>Click a citation number to view its source passage here.</p>
        </div>
      </aside>
    )
  }

  return (
    <aside className="sourceviewer">
      <div className="sv-topbar">
        <div className="sv-tabs">
          {tabs.map((c) => (
            <button
              key={c.chunk_id}
              className={`sv-tab ${c.chunk_id === activeCitation?.chunk_id ? 'active' : ''}`}
              onClick={() => onSelectChunk(c.chunk_id)}
            >
              {c.ticker} FY{c.fiscal_year} &middot; {c.item_section}
            </button>
          ))}
        </div>
      </div>
      <div className="sv-scroll" ref={containerRef}>
        {activeChunk ? (
          <div className="sv-page">
            <ContentBlocks content={activeChunk.content} quote={activeCitation?.quote} />
          </div>
        ) : (
          <p className="sv-missing">Source content not found.</p>
        )}
      </div>
    </aside>
  )
}

export default SourceViewer
