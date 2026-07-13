// The mockup places citation numbers INLINE mid-sentence (hand-authored HTML).
// We can't do that: Citation.quote is an excerpt of the SOURCE chunk, not
// necessarily a literal substring of the LLM's answer text, so we can't
// reliably compute where in the answer prose each citation belongs. Citation
// badges are rendered as a row after the answer instead — still clickable,
// still jump to the highlighted source, just not embedded mid-sentence.
import ConfidenceBadge from './ConfidenceBadge'
import SourcePanel from './SourcePanel'

function UserBubble({ text }) {
  return (
    <div className="msg user">
      <div className="bubble">{text}</div>
    </div>
  )
}

function BotShell({ children }) {
  return (
    <div className="msg bot">
      <div className="bot-row">
        <div className="avatar">L</div>
        <div className="bot-content">{children}</div>
      </div>
    </div>
  )
}

function BotMessage({ entry, onCitationClick }) {
  if (entry.status === 'loading') {
    return (
      <BotShell>
        <p className="bot-thinking">Thinking&hellip;</p>
      </BotShell>
    )
  }

  if (entry.status === 'error') {
    return (
      <BotShell>
        <p className="bot-error">{entry.errorMessage || 'Something went wrong reaching the server.'}</p>
      </BotShell>
    )
  }

  const response = entry.response

  if (!response.has_answer) {
    return (
      <BotShell>
        <div className="bot-refusal">{response.answer}</div>
      </BotShell>
    )
  }

  return (
    <BotShell>
      <div className="bot-text">
        <p>{response.answer}</p>
        {response.citations.length > 0 && (
          <div className="cite-row">
            {response.citations.map((c, i) => (
              <span
                key={`${c.chunk_id}-${i}`}
                className="cite"
                onClick={() => onCitationClick(response, c.chunk_id)}
              >
                {i + 1}
              </span>
            ))}
          </div>
        )}
      </div>
      <ConfidenceBadge level={response.confidence} />
      {response.citations.length > 0 && (
        <SourcePanel
          citations={response.citations}
          onCitationClick={(chunkId) => onCitationClick(response, chunkId)}
        />
      )}
    </BotShell>
  )
}

function Message({ entry, onCitationClick }) {
  if (entry.role === 'user') return <UserBubble text={entry.text} />
  return <BotMessage entry={entry} onCitationClick={onCitationClick} />
}

export default Message
