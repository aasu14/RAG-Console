import { useEffect, useState, useCallback } from 'react'
import { api } from './api'
import ProvidersPage from './components/ProvidersPage'
import DataPage from './components/DataPage'
import QueryPage from './components/QueryPage'
import ConfigPage from './components/ConfigPage'
import HistoryPage from './components/HistoryPage'
import Toast from './components/Toast'

const PAGES = [
  { id: 'providers', label: 'Providers' },
  { id: 'data', label: 'Data' },
  { id: 'query', label: 'Query' },
  { id: 'history', label: 'History' },
  { id: 'config', label: 'Config' },
]

export default function App() {
  const [page, setPage] = useState('providers')
  const [session, setSession] = useState(null)
  const [providers, setProviders] = useState(null)
  const [toast, setToast] = useState(null)

  const refreshSession = useCallback(async () => {
    try {
      const s = await api.session()
      setSession(s)
    } catch (e) {
      setToast({ kind: 'err', msg: `Failed to load session: ${e.message}` })
    }
  }, [])

  const loadProviders = useCallback(async () => {
    try {
      const p = await api.providers()
      setProviders(p)
    } catch (e) {
      setToast({ kind: 'err', msg: `Failed to load providers: ${e.message}` })
    }
  }, [])

  useEffect(() => {
    loadProviders()
    refreshSession()
  }, [loadProviders, refreshSession])

  const notify = (kind, msg) => {
    setToast({ kind, msg })
    setTimeout(() => setToast(null), 4000)
  }

  const counts = {
    providers: session?.llm?.provider === 'mock' && session?.embedder?.provider === 'hash' ? '!' : '',
    data: session?.n_sources || 0,
    history: session?.history_count || 0,
  }

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-header">
          <span className="dot" />
          RAG Console
        </div>
        {PAGES.map((p) => (
          <div
            key={p.id}
            className={`nav-item ${page === p.id ? 'active' : ''}`}
            onClick={() => setPage(p.id)}
          >
            <span>{p.label}</span>
            {counts[p.id] !== undefined && counts[p.id] !== 0 && counts[p.id] !== '' && (
              <span className="nav-badge">{counts[p.id]}</span>
            )}
            {counts[p.id] === '!' && (
              <span className="nav-badge" style={{ color: 'var(--warn)' }}>!</span>
            )}
          </div>
        ))}
        <div className="sidebar-footer">
          {session ? (
            <>
              <div>session: <span className="mono">{session.session_id.slice(0, 8)}…</span></div>
              <div className="faint">
                LLM: {session.llm.provider} · Embed: {session.embedder.provider}
              </div>
            </>
          ) : 'loading...'}
        </div>
      </aside>

      <main className="main">
        {page === 'providers' && (
          <ProvidersPage
            session={session}
            providers={providers}
            onChange={refreshSession}
            notify={notify}
          />
        )}
        {page === 'data' && (
          <DataPage session={session} onChange={refreshSession} notify={notify} />
        )}
        {page === 'query' && (
          <QueryPage session={session} onChange={refreshSession} notify={notify} />
        )}
        {page === 'history' && <HistoryPage notify={notify} />}
        {page === 'config' && (
          <ConfigPage session={session} onChange={refreshSession} notify={notify} />
        )}
      </main>

      {toast && <Toast {...toast} />}
    </div>
  )
}
