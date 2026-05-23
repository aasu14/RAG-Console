import { useEffect, useRef, useState } from 'react'
import { api } from '../api'

export default function DataPage({ session, onChange, notify }) {
  const [tab, setTab] = useState('upload')
  const [sources, setSources] = useState([])
  const [loading, setLoading] = useState(false)
  const fileRef = useRef()
  const [dragging, setDragging] = useState(false)
  const [pathInput, setPathInput] = useState('')
  const [urlInput, setUrlInput] = useState('')
  const [textTitle, setTextTitle] = useState('')
  const [textContent, setTextContent] = useState('')

  const refresh = async () => {
    try {
      const r = await api.listSources()
      setSources(r.sources)
    } catch (e) {
      notify('err', e.message)
    }
  }

  useEffect(() => { refresh() }, [])

  const handleUpload = async (fileList) => {
    if (!fileList || fileList.length === 0) return
    setLoading(true)
    try {
      const r = await api.ingestUpload(Array.from(fileList))
      notify('ok', `Added ${r.added.length} file(s)${r.skipped.length ? `, skipped ${r.skipped.length}` : ''}`)
      await refresh()
      onChange()
    } catch (e) {
      notify('err', e.message)
    } finally {
      setLoading(false)
    }
  }

  const handlePath = async () => {
    if (!pathInput.trim()) return
    setLoading(true)
    try {
      const r = await api.ingestPath(pathInput)
      notify('ok', `Added ${r.added.length} file(s)${r.skipped.length ? `, skipped ${r.skipped.length}` : ''}`)
      setPathInput('')
      await refresh()
      onChange()
    } catch (e) {
      notify('err', e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleUrl = async () => {
    if (!urlInput.trim()) return
    setLoading(true)
    try {
      await api.ingestUrl(urlInput)
      notify('ok', 'Fetched and indexed')
      setUrlInput('')
      await refresh()
      onChange()
    } catch (e) {
      notify('err', e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleText = async () => {
    if (!textContent.trim()) return
    setLoading(true)
    try {
      await api.ingestText(textTitle, textContent)
      notify('ok', 'Indexed')
      setTextTitle('')
      setTextContent('')
      await refresh()
      onChange()
    } catch (e) {
      notify('err', e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleClear = async () => {
    if (!confirm('Clear all indexed documents for this session?')) return
    try {
      await api.clearSources()
      notify('ok', 'Cleared')
      await refresh()
      onChange()
    } catch (e) {
      notify('err', e.message)
    }
  }

  return (
    <>
      <div className="page-header">
        <h1>Data</h1>
        <div className="subtitle">
          Load documents to index. Supported: .txt, .md, .pdf via filesystem or upload.
          URL and paste-text are also supported.
        </div>
      </div>

      <div className="card">
        <div className="tabs">
          <div className={`tab ${tab === 'upload' ? 'active' : ''}`} onClick={() => setTab('upload')}>Upload</div>
          <div className={`tab ${tab === 'path' ? 'active' : ''}`} onClick={() => setTab('path')}>Filesystem path</div>
          <div className={`tab ${tab === 'url' ? 'active' : ''}`} onClick={() => setTab('url')}>URL</div>
          <div className={`tab ${tab === 'text' ? 'active' : ''}`} onClick={() => setTab('text')}>Paste text</div>
        </div>

        {tab === 'upload' && (
          <div>
            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onClick={() => fileRef.current?.click()}
              onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragging(false)
                handleUpload(e.dataTransfer.files)
              }}
            >
              <div style={{ fontSize: 14, marginBottom: 6 }}>
                Drop files here or click to browse
              </div>
              <div className="faint" style={{ fontSize: 11 }}>
                .txt, .md, .pdf
              </div>
              <input
                ref={fileRef}
                type="file"
                multiple
                accept=".txt,.md,.pdf"
                style={{ display: 'none' }}
                onChange={(e) => handleUpload(e.target.files)}
              />
            </div>
          </div>
        )}

        {tab === 'path' && (
          <div className="row">
            <div className="grow-2">
              <label>Server-side path (file or directory)</label>
              <input
                value={pathInput}
                onChange={(e) => setPathInput(e.target.value)}
                placeholder="/home/user/docs or ./data"
                onKeyDown={(e) => e.key === 'Enter' && handlePath()}
              />
            </div>
            <div className="actions">
              <button className="primary" onClick={handlePath} disabled={loading || !pathInput}>
                {loading ? 'Loading...' : 'Ingest'}
              </button>
            </div>
          </div>
        )}

        {tab === 'url' && (
          <div className="row">
            <div className="grow-2">
              <label>URL</label>
              <input
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="https://example.com/article"
                onKeyDown={(e) => e.key === 'Enter' && handleUrl()}
              />
            </div>
            <div className="actions">
              <button className="primary" onClick={handleUrl} disabled={loading || !urlInput}>
                {loading ? 'Fetching...' : 'Fetch'}
              </button>
            </div>
          </div>
        )}

        {tab === 'text' && (
          <div>
            <div className="field">
              <label>Title</label>
              <input value={textTitle} onChange={(e) => setTextTitle(e.target.value)} placeholder="optional" />
            </div>
            <div className="field">
              <label>Content</label>
              <textarea
                value={textContent}
                onChange={(e) => setTextContent(e.target.value)}
                rows={8}
                placeholder="Paste text to index..."
              />
            </div>
            <button className="primary" onClick={handleText} disabled={loading || !textContent}>
              {loading ? 'Indexing...' : 'Add'}
            </button>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-title">
          <span>Indexed sources ({sources.length})</span>
          {sources.length > 0 && (
            <button className="danger ghost" onClick={handleClear}>Clear all</button>
          )}
        </div>
        {sources.length === 0 ? (
          <div className="empty">No sources indexed yet.</div>
        ) : (
          <div className="source-list">
            {sources.map((s) => (
              <div key={s.doc_id} className="source-item">
                <div>
                  <div className="name">{s.source}</div>
                  <div className="meta">
                    {s.doc_type} · {s.char_count} chars · v{s.version}
                  </div>
                </div>
                <div className="faint mono">{s.doc_id}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  )
}
