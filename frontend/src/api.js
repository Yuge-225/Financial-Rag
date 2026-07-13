// Thin fetch() wrappers around the FastAPI backend (api/main.py, api/routes/ask.py).
// TODO before real deployment: move BASE_URL to an env var (import.meta.env.VITE_API_URL)
// instead of hardcoding localhost.
const BASE_URL = 'http://localhost:8000'

export async function askQuestion({ question, ticker, fiscal_year }) {
  const res = await fetch(`${BASE_URL}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, ticker, fiscal_year }),
  })
  if (!res.ok) {
    throw new Error(`Request failed (${res.status})`)
  }
  return res.json() // shape: RAGResponse (answer, citations, retrieved_contexts, has_answer, confidence)
}

export async function getCompanies() {
  const res = await fetch(`${BASE_URL}/companies`)
  if (!res.ok) {
    throw new Error(`Request failed (${res.status})`)
  }
  return res.json() // shape: { tickers: string[], fiscal_years: number[] }
}
