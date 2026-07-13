// confidence comes straight from RAGResponse.confidence (Layer 6 computes it
// from the top rerank score — not asked from the LLM, see generation/chain.py).
const LABELS = {
  high: 'High confidence',
  medium: 'Medium confidence',
  low: 'Low confidence',
}

function ConfidenceBadge({ level }) {
  const key = LABELS[level] ? level : 'low'
  return (
    <div className={`confidence conf-${key}`}>
      <span className="dot" />
      {LABELS[key]}
    </div>
  )
}

export default ConfidenceBadge
