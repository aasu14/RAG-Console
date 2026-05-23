// Centralized API client. Always include credentials (cookies) so the
// session ID round-trips.

const base = ''

async function request(path, opts = {}) {
  const res = await fetch(base + path, {
    credentials: 'include',
    ...opts,
    headers: {
      'Content-Type': 'application/json',
      ...(opts.headers || {}),
    },
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail || JSON.stringify(body)
    } catch {}
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json()
}

export const api = {
  health: () => request('/api/health'),
  providers: () => request('/api/providers'),
  session: () => request('/api/session'),
  setLLM: (provider, settings) =>
    request('/api/session/llm', {
      method: 'POST',
      body: JSON.stringify({ provider, settings }),
    }),
  setEmbedder: (provider, settings) =>
    request('/api/session/embedder', {
      method: 'POST',
      body: JSON.stringify({ provider, settings }),
    }),
  testConnections: () => request('/api/session/test', { method: 'POST' }),
  setPipelineTuning: (tuning) =>
    request('/api/session/pipeline', {
      method: 'POST',
      body: JSON.stringify(tuning),
    }),
  getConfig: () => request('/api/session/config'),
  resetSession: () => request('/api/session', { method: 'DELETE' }),

  ingestText: (title, content) =>
    request('/api/ingest/text', {
      method: 'POST',
      body: JSON.stringify({ title, content }),
    }),
  ingestUrl: (url, title) =>
    request('/api/ingest/url', {
      method: 'POST',
      body: JSON.stringify({ url, title }),
    }),
  ingestPath: (path) =>
    request('/api/ingest/path', {
      method: 'POST',
      body: JSON.stringify({ path }),
    }),
  ingestUpload: async (files) => {
    const form = new FormData()
    for (const f of files) form.append('files', f)
    const res = await fetch('/api/ingest/upload', {
      method: 'POST',
      credentials: 'include',
      body: form,
    })
    if (!res.ok) {
      let detail = res.statusText
      try {
        const body = await res.json()
        detail = body.detail || JSON.stringify(body)
      } catch {}
      throw new Error(`${res.status}: ${detail}`)
    }
    return res.json()
  },
  listSources: () => request('/api/sources'),
  clearSources: () => request('/api/sources', { method: 'DELETE' }),

  query: (q) =>
    request('/api/query', {
      method: 'POST',
      body: JSON.stringify({ query: q }),
    }),
  trace: (id) => request(`/api/trace/${id}`),
  history: () => request('/api/history'),
}
