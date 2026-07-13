// "This session" replaces the mockup's fake persisted "Recent" history — we
// have no backend storage for conversation history yet (conversation_id is a
// reserved field, not implemented), so we only show what's asked THIS session,
// honestly, rather than implying a memory feature that doesn't exist.
function Sidebar({ companies, sessionQuestions, onNewConversation }) {
  return (
    <aside className="nav">
      <div className="nav-brand">
        <div className="mark">L</div>
        <div>
          <div className="name">Ledger</div>
          <div className="sub">FINANCIAL RAG</div>
        </div>
      </div>

      <div className="nav-newchat" onClick={onNewConversation}>
        <span>+</span>
        <span>New conversation</span>
      </div>

      <div className="nav-section">This session</div>
      <ul className="nav-list">
        {sessionQuestions.length === 0 && <li className="nav-item nav-empty">No questions yet</li>}
        {sessionQuestions.map((q) => (
          <li key={q.id} className="nav-item">
            <span className="t">{q.text}</span>
          </li>
        ))}
      </ul>

      <div className="nav-docs">
        <div className="nav-section" style={{ paddingTop: 0 }}>Connected filings</div>
        {companies.tickers.length === 0 && <div className="doc-row">Loading&hellip;</div>}
        {companies.tickers.flatMap((ticker) =>
          companies.fiscal_years.map((year) => (
            <div className="doc-row" key={`${ticker}-${year}`}>
              <span className="dot" />
              <span className="fname">{ticker} 10-K FY{year}</span>
            </div>
          ))
        )}
      </div>
    </aside>
  )
}

export default Sidebar
