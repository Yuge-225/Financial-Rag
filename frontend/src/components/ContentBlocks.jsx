// Renders a retrieved chunk's raw content (Chunk.content — plain paragraphs,
// or a table-enriched chunk whose content is "<NL description>\n\n<markdown table>",
// see ingestion/table_enrich.py) as real HTML, with the cited quote highlighted.

// Splits content into paragraph/table blocks. A block is a table if its second
// line looks like a markdown separator row ("|---|---|" etc).
function parseContentBlocks(content) {
  const blocks = content.split(/\n\s*\n/).filter((b) => b.trim())
  return blocks.map((block) => {
    const lines = block.split('\n').filter((l) => l.trim())
    const looksLikeTable =
      lines.length >= 2 &&
      lines[0].includes('|') &&
      /^\|?[\s:|-]+\|?$/.test(lines[1].trim())

    if (!looksLikeTable) {
      return { type: 'paragraph', text: block.trim() }
    }

    const toCells = (line) => {
      const cells = line.split('|').map((c) => c.trim())
      // A well-formed markdown row starts/ends with "|", which produces an
      // empty leading/trailing cell after split() — drop those.
      if (cells[0] === '') cells.shift()
      if (cells[cells.length - 1] === '') cells.pop()
      return cells
    }
    const rawRows = lines.filter((_, i) => i !== 1).map(toCells) // line 1 is the --- separator
    const rows = rawRows.map(normalizeRow).filter(Boolean)
    return { type: 'table', rows }
  })
}

// The source tables (Layer 2's HTML->markdown conversion) put the "$" sign in
// its OWN cell, separate from the number — e.g. a row literally looks like
// ["Products", "$", "294,866", "$", "298,085"]. Rendered as-is, that's a
// sparse mess of single-character columns and blank spacer cells. This merges
// each "$" into the following cell ("$ 294,866") and drops now-empty spacer
// cells, while keeping ONE leading empty cell when the row has no label (e.g.
// a date-header row) so it still lines up under the label column of data rows.
function normalizeRow(cells) {
  const merged = []
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === '$' && cells[i + 1] !== undefined) {
      merged.push(cells[i + 1] ? `$ ${cells[i + 1]}` : '$')
      i++ // the next cell was consumed into this merge
    } else {
      merged.push(cells[i])
    }
  }
  const leadingEmpty = merged[0] === ''
  const nonEmpty = merged.filter((c) => c !== '')
  if (nonEmpty.length === 0) return null // fully blank spacer row — drop it
  return leadingEmpty ? ['', ...nonEmpty] : nonEmpty
}

// The prompt (generation/prompt.py) requires the LLM to quote verbatim from
// context, so a case-insensitive substring search is enough to locate it.
function highlightText(text, quote) {
  if (!quote) return text
  const idx = text.toLowerCase().indexOf(quote.toLowerCase())
  if (idx === -1) return text
  return (
    <>
      {text.slice(0, idx)}
      <mark className="hl">{text.slice(idx, idx + quote.length)}</mark>
      {text.slice(idx + quote.length)}
    </>
  )
}

function ContentBlocks({ content, quote }) {
  const blocks = parseContentBlocks(content)
  return (
    <>
      {blocks.map((block, i) => {
        if (block.type === 'table') {
          const maxCols = Math.max(...block.rows.map((r) => r.length))
          return (
            <table className="src-tbl" key={i}>
              <tbody>
                {block.rows.map((row, ri) => (
                  <tr key={ri}>
                    {row.length === 1 ? (
                      // A lone cell (e.g. "Net sales:") is a section label,
                      // not a one-column data row — span it across the table.
                      <td className="section-row" colSpan={maxCols}>
                        {highlightText(row[0], quote)}
                      </td>
                    ) : (
                      row.map((cell, ci) =>
                        ri === 0 ? (
                          <th key={ci}>{cell}</th>
                        ) : (
                          <td key={ci}>{highlightText(cell, quote)}</td>
                        )
                      )
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          )
        }
        return <p key={i}>{highlightText(block.text, quote)}</p>
      })}
    </>
  )
}

export default ContentBlocks
