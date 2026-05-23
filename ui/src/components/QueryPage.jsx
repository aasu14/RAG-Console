import { useState } from 'react'
import { api } from '../api'

function TraceView({ events }) {
  if (!events || events.length === 0) return null
  return (
    <div className="trace">
      {events.map((e, i) => (
        <div key={i} className="trace-event">
          <div>
            <span className="ts">[{e.timestamp.split('T')[1]?.split('.')[0]}]</span>{' '}
            <span className="stage">{e.stage}</span>
          </div>
          <pre>{JSON.stringify(e.data, null, 2)}</pre>
        </div>
      ))}
    </div>
  )
}

function AnswerView({ result }) {
  if (!result) return null
  const a = result.answer
  return (
    <>
      <div className="card">
        <div className="card-title">
          <span>Answer</span>
          <span className="meta">
            {a.refused ? (
              <span className="status refused"><span className="indicator" />refused</span>
            ) : (
              <span className="status ok"><span className="indicator" />confidence {a.confidence.toFixed(3)}</span>
            )}
          </span>
        </div>

        {a.refused ? (
          <div className="answer-box refused">
            Refused: {a.refusal_reason || 'insufficient evidence'}
          </div>
        ) : (
          <div className="answer-box">{a.text}</div>
        )}

        {a.citations && a.citations.length > 0 && (
          <div className="citations">
            <div className="dim" style={{ fontSize: 11, marginBottom: 6 }}>
              Citations ({a.citations.length})
            </div>
            {a.citations.map((c) => (
              <div key={c.chunk_id} className="citation">
                <span className="src">{c.source}</span>
                {c.page != null && <span className="faint">page {c.page}</span>}
                <span className="id">{c.chunk_id}</span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-title">
          <span>Trace</span>
          <span className="meta mono">{result.trace_id}</span>
        </div>
        <TraceView events={result.events} />
      </div>
    </>
  )
}

export default function QueryPage({ session, onChange, notify }) {
  const [query, setQuery] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const submit = async () => {
    if (!query.trim()) return
    setLoading(true)
    setResult(null)
    try {
      const r = await api.query(query)
      setResult(r)
      onChange()
    } catch (e) {
      notify('err', e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleKey = (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) submit()
  }

  return (
    <>
      <div className="page-header">
        <h1>Query</h1>
        <div className="subtitle">
          Ask a question against your indexed documents. Press <span className="kbd">Cmd/Ctrl+Enter</span> to submit.
        </div>
      </div>

      <div className="card">
        <div className="field">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKey}
            rows={3}
            placeholder="What does the document say about..."
          />
        </div>
        <div className="row">
          <div className="faint" style={{ fontSize: 12 }}>
            {session?.n_sources ? `${session.n_sources} sources indexed` : 'No sources — load data first'}
          </div>
          <div className="actions">
            <button className="primary" onClick={submit} disabled={loading || !query || !session?.n_sources}>
              {loading ? 'Thinking...' : 'Ask'}
            </button>
          </div>
        </div>
      </div>

      <AnswerView result={result} />
    </>
  )
}
