import { useEffect, useRef, useState } from 'react'
import './App.css'
import Sidebar from './components/Sidebar'
import ChatPanel from './components/ChatPanel'
import SourceViewer from './components/SourceViewer'
import { askQuestion, getCompanies } from './api'

let nextId = 1
function makeId() {
  return nextId++
}

function App() {
  const [companies, setCompanies] = useState({ tickers: [], fiscal_years: [] })
  const [messages, setMessages] = useState([])
  // null until a citation is clicked; then { citations, retrievedContexts, activeChunkId }
  const [activeCitations, setActiveCitations] = useState(null)
  const chatScrollRef = useRef(null)

  useEffect(() => {
    getCompanies()
      .then(setCompanies)
      .catch(() => {
        // backend not reachable yet — leave companies empty, Sidebar shows "Loading…"
      })
  }, [])

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight
    }
  }, [messages])

  function handleSend(text) {
    const userEntry = { id: makeId(), role: 'user', text }
    const botId = makeId()
    const botEntry = { id: botId, role: 'bot', status: 'loading', response: null, errorMessage: null }
    setMessages((prev) => [...prev, userEntry, botEntry])

    // No manual scope selector by design — ticker/fiscal_year stay unset and
    // retrieval scopes itself from the question text alone (see ChatPanel.jsx).
    askQuestion({ question: text })
      .then((response) => {
        setMessages((prev) => prev.map((m) => (m.id === botId ? { ...m, status: 'done', response } : m)))
      })
      .catch((err) => {
        setMessages((prev) =>
          prev.map((m) => (m.id === botId ? { ...m, status: 'error', errorMessage: err.message } : m))
        )
      })
  }

  function handleCitationClick(response, chunkId) {
    setActiveCitations({
      citations: response.citations,
      retrievedContexts: response.retrieved_contexts,
      activeChunkId: chunkId,
    })
  }

  function handleSelectChunk(chunkId) {
    setActiveCitations((prev) => (prev ? { ...prev, activeChunkId: chunkId } : prev))
  }

  function handleNewConversation() {
    setMessages([])
    setActiveCitations(null)
  }

  const sessionQuestions = messages.filter((m) => m.role === 'user')

  return (
    <div className="app">
      <Sidebar companies={companies} sessionQuestions={sessionQuestions} onNewConversation={handleNewConversation} />
      <ChatPanel
        messages={messages}
        onSend={handleSend}
        onCitationClick={handleCitationClick}
        chatScrollRef={chatScrollRef}
      />
      <SourceViewer activeCitations={activeCitations} onSelectChunk={handleSelectChunk} />
    </div>
  )
}

export default App
