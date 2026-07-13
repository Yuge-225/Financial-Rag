// The collapsible citation list under a bot answer. `item_section` (e.g.
// "Item 8") is shown instead of a page number — Citation.page is really an
// element index, not a real PDF page, and must not be displayed as "p.X"
// (a rule established back in Layer 6 / models.py).
function SourcePanel({ citations, onCitationClick }) {
  return (
    <details className="source-panel" open>
      <summary>
        {citations.length} citation{citations.length > 1 ? 's' : ''}
        <span className="arrow">&rsaquo;</span>
      </summary>
      {citations.map((c, i) => (
        <div key={`${c.chunk_id}-${i}`} className="source-row" onClick={() => onCitationClick(c.chunk_id)}>
          <div className="tag">{i + 1}</div>
          <div className="meta">
            <div>
              <span className="fname">{c.ticker} FY{c.fiscal_year} 10-K</span>
              <span className="loc">{c.item_section}</span>
            </div>
            <div className="snip">&ldquo;{c.quote}&rdquo;</div>
          </div>
          <div className="go">&rarr;</div>
        </div>
      ))}
    </details>
  )
}

export default SourcePanel
