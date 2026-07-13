import { useState } from 'react'
import Message from './Message'

// No filter controls by design — the user types scope in plain language
// ("Apple's net income in fiscal 2024", "compare 2020 to 2024") and retrieval
// figures out what's relevant from the question text itself. Kept the app
// honest about what it can infer vs what needs an explicit selector.
function ChatPanel({ messages, onSend, onCitationClick, chatScrollRef }) {
  const [draft, setDraft] = useState('')

  function submit() {
    const text = draft.trim()
    if (!text) return
    onSend(text)
    setDraft('')
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  return (
    <main className="chat">
      <div className="chat-topbar">
        <div className="chat-title">Ask about a 10-K filing</div>
      </div>

      <div className="chat-scroll" ref={chatScrollRef}>
        {messages.length === 0 && (
          <p className="chat-empty">Ask a question about the connected 10-K filings to get started.</p>
        )}
        {messages.map((entry) => (
          <Message key={entry.id} entry={entry} onCitationClick={onCitationClick} />
        ))}
      </div>

      <div className="chat-inputbar">
        <div className="input-shell">
          <textarea
            rows={1}
            placeholder="e.g. What was Apple's net income in fiscal 2024?"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <button className="send-btn" onClick={submit} title="Send">&uarr;</button>
        </div>
        <div className="input-hint">
          Answers are grounded in the connected filings &middot; every figure is click-to-source
        </div>
      </div>
    </main>
  )
}

export default ChatPanel
