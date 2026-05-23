"""FastAPI server.

Endpoints:
- GET  /api/providers              List available LLM and embedder providers
- GET  /api/session                Current session info (creates one if missing)
- POST /api/session/llm            Set LLM provider + credentials
- POST /api/session/embedder       Set embedder provider + credentials
- POST /api/session/test           Test the configured connections
- POST /api/session/pipeline       Update pipeline tuning (chunk size, thresholds, etc.)
- GET  /api/session/config         Get current config snapshot
- POST /api/ingest/upload          Upload one or more files
- POST /api/ingest/path            Ingest from a server-side filesystem path
- POST /api/ingest/url             Ingest from a URL
- POST /api/ingest/text            Ingest pasted text
- GET  /api/sources                List ingested sources for this session
- DELETE /api/sources              Clear all ingested data
- POST /api/query                  Ask a question
- GET  /api/trace/{trace_id}       Get full trace for a query
- GET  /api/health                 Health check

Static UI is served from /ui/dist if present.
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    Cookie, Depends, FastAPI, File, HTTPException, Response, UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Make `rag` importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import EMBEDDERS, LLMS, load_pipeline  # noqa: E402
from rag.ingest import Ingestor  # noqa: E402
from rag.interfaces import Document  # noqa: E402
from rag.observability import InMemoryTracer  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.providers import (  # noqa: E402
    EMBEDDER_PROVIDERS, LLM_PROVIDERS, provider_catalog,
)
from rag.sessions import SessionManager, SessionState  # noqa: E402

logger = logging.getLogger("rag.server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


# ---------------- App setup ----------------

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "dev.yaml"
UI_DIST = Path(__file__).resolve().parent.parent / "ui" / "dist"
SESSION_COOKIE = "rag_session"
SESSION_TTL = int(os.environ.get("RAG_SESSION_TTL", "3600"))

sessions = SessionManager(ttl_seconds=SESSION_TTL)
ingestor = Ingestor()

app = FastAPI(title="RAG Console", version="0.1.0")

# CORS for the dev React server (vite at :5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- Helpers ----------------

def get_session(
    response: Response,
    rag_session: str | None = Cookie(default=None, alias=SESSION_COOKIE),
) -> SessionState:
    state = sessions.get_or_create(rag_session)
    # Refresh cookie on every request
    response.set_cookie(
        key=SESSION_COOKIE,
        value=state.session_id,
        max_age=SESSION_TTL,
        httponly=True,
        samesite="lax",
    )
    return state


def _mask_secrets(settings: dict[str, Any]) -> dict[str, Any]:
    """Replace credential-like values with a placeholder before sending to the UI."""
    masked = {}
    for k, v in settings.items():
        if any(s in k.lower() for s in ("key", "secret", "token", "password")):
            masked[k] = "••••" if v else ""
        else:
            masked[k] = v
    return masked


def _build_pipeline_for(state: SessionState) -> RAGPipeline:
    """(Re)build the per-session pipeline using the current credentials and overrides."""
    overrides = {
        "backends": {
            "llm": state.llm_provider,
            "llm_settings": state.llm_settings,
            "embedder": state.embedder_provider,
            "embedder_settings": state.embedder_settings,
        },
    }
    if state.pipeline_overrides:
        # Merge UI-side tuning overrides (chunk_size, thresholds, etc.) into the
        # top-level YAML config, not the backends section.
        for section, vals in state.pipeline_overrides.items():
            overrides.setdefault(section, {}).update(vals)
    return load_pipeline(CONFIG_PATH, overrides=overrides)


def get_pipeline(state: SessionState):
    if state.pipeline is None or state.pipeline_dirty:
        state.pipeline = _build_pipeline_for(state)
        state.pipeline_dirty = False
        # Re-ingest existing sources into the new pipeline
        if state.sources:
            docs = [_source_to_doc(s) for s in state.sources]
            state.pipeline.ingest_documents(docs)
    return state.pipeline


def _source_to_doc(src: dict[str, Any]) -> Document:
    return Document(
        doc_id=src["doc_id"],
        source=src["source"],
        content=src["content"],
        doc_type=src["doc_type"],
        created_at=datetime.fromisoformat(src["created_at"]),
        metadata=src.get("metadata", {}),
        version=src.get("version", 1),
    )


# ---------------- Request models ----------------

class ProviderConfig(BaseModel):
    provider: str
    settings: dict[str, Any] = Field(default_factory=dict)


class PipelineTuning(BaseModel):
    pipeline: dict[str, Any] | None = None
    confidence: dict[str, Any] | None = None
    fallback: dict[str, Any] | None = None


class TextIngestion(BaseModel):
    title: str
    content: str


class UrlIngestion(BaseModel):
    url: str
    title: str | None = None


class PathIngestion(BaseModel):
    path: str


class QueryRequest(BaseModel):
    query: str


# ---------------- Routes ----------------

@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "sessions": sessions.count()}


@app.get("/api/providers")
def get_providers() -> dict:
    """Catalog of providers + which Python packages are actually installed."""
    catalog = provider_catalog()
    installed = {}
    for category in catalog.values():
        for p in category:
            pkg = p["requires_package"]
            if pkg is None:
                p["installed"] = True
                continue
            if pkg not in installed:
                try:
                    __import__(pkg)
                    installed[pkg] = True
                except ImportError:
                    installed[pkg] = False
            p["installed"] = installed[pkg]
    return catalog


@app.get("/api/session")
def get_session_info(state: SessionState = Depends(get_session)) -> dict:
    return {
        "session_id": state.session_id,
        "llm": {
            "provider": state.llm_provider,
            "settings": _mask_secrets(state.llm_settings),
        },
        "embedder": {
            "provider": state.embedder_provider,
            "settings": _mask_secrets(state.embedder_settings),
        },
        "pipeline_overrides": state.pipeline_overrides,
        "n_sources": len(state.sources),
        "history_count": len(state.history),
    }


@app.post("/api/session/llm")
def set_llm(cfg: ProviderConfig, state: SessionState = Depends(get_session)) -> dict:
    if cfg.provider not in LLM_PROVIDERS:
        raise HTTPException(400, f"Unknown LLM provider: {cfg.provider}")
    spec = LLM_PROVIDERS[cfg.provider]
    for field_def in spec.fields:
        if field_def.required and not cfg.settings.get(field_def.key):
            raise HTTPException(400, f"Missing required field: {field_def.key}")
    state.llm_provider = cfg.provider
    state.llm_settings = dict(cfg.settings)
    state.pipeline_dirty = True
    return {"ok": True, "provider": cfg.provider}


@app.post("/api/session/embedder")
def set_embedder(cfg: ProviderConfig, state: SessionState = Depends(get_session)) -> dict:
    if cfg.provider not in EMBEDDER_PROVIDERS:
        raise HTTPException(400, f"Unknown embedder provider: {cfg.provider}")
    spec = EMBEDDER_PROVIDERS[cfg.provider]
    for field_def in spec.fields:
        if field_def.required and not cfg.settings.get(field_def.key):
            raise HTTPException(400, f"Missing required field: {field_def.key}")
    state.embedder_provider = cfg.provider
    state.embedder_settings = dict(cfg.settings)
    state.pipeline_dirty = True
    # Embedder change invalidates the index — must re-ingest
    state.sources = []
    return {"ok": True, "provider": cfg.provider}


@app.post("/api/session/test")
def test_connections(state: SessionState = Depends(get_session)) -> dict:
    """Try instantiating the configured providers and embedding a probe string."""
    results: dict[str, Any] = {"llm": None, "embedder": None}
    # Test embedder
    try:
        ctor = EMBEDDERS[state.embedder_provider]
        emb = ctor(state.embedder_settings)
        probe = emb.embed(["connection test"])
        results["embedder"] = {"ok": True, "dim": len(probe[0]) if probe else 0}
    except Exception as e:
        results["embedder"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    # Test LLM
    try:
        ctor = LLMS[state.llm_provider]
        llm = ctor(state.llm_settings)
        # A minimal generation call to verify auth + connectivity
        out = llm.generate(
            prompt="Respond with the single word: ok",
            context=[],
            max_tokens=5,
            temperature=0.0,
        )
        results["llm"] = {"ok": True, "response": out[:80]}
    except Exception as e:
        results["llm"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return results


@app.post("/api/session/pipeline")
def set_pipeline_tuning(tuning: PipelineTuning, state: SessionState = Depends(get_session)) -> dict:
    overrides: dict[str, Any] = {}
    if tuning.pipeline:
        overrides["pipeline"] = tuning.pipeline
    if tuning.confidence:
        overrides["confidence"] = tuning.confidence
    if tuning.fallback:
        overrides["fallback"] = tuning.fallback
    state.pipeline_overrides = overrides
    state.pipeline_dirty = True
    return {"ok": True, "overrides": overrides}


@app.get("/api/session/config")
def get_full_config(state: SessionState = Depends(get_session)) -> dict:
    """Return the resolved config after merging YAML + session overrides."""
    from rag.config import _load_yaml, _deep_merge
    base = _load_yaml(CONFIG_PATH)
    merged = _deep_merge(base, state.pipeline_overrides)
    return merged


@app.delete("/api/session")
def reset_session(
    response: Response,
    state: SessionState = Depends(get_session),
) -> dict:
    sessions.delete(state.session_id)
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


# ---- Ingestion ----

def _add_source(state: SessionState, doc: Document) -> dict:
    src = {
        "doc_id": doc.doc_id,
        "source": doc.source,
        "content": doc.content,
        "doc_type": doc.doc_type,
        "created_at": doc.created_at.isoformat(),
        "metadata": dict(doc.metadata),
        "version": doc.version,
        "char_count": len(doc.content),
    }
    state.sources.append(src)
    pipeline = get_pipeline(state)
    pipeline.ingest_documents([doc])
    return src


@app.post("/api/ingest/upload")
async def ingest_upload(
    files: list[UploadFile] = File(...),
    state: SessionState = Depends(get_session),
) -> dict:
    added = []
    skipped = []
    for upload in files:
        suffix = Path(upload.filename).suffix.lower()
        if suffix not in (".txt", ".md", ".pdf"):
            skipped.append({"name": upload.filename, "reason": "unsupported type"})
            continue
        raw = await upload.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)
        try:
            doc = ingestor.ingest_path(tmp_path)
            if doc is None:
                skipped.append({"name": upload.filename, "reason": "duplicate or empty"})
                continue
            # Replace temp path in source with original filename for the UI
            doc = Document(
                doc_id=doc.doc_id,
                source=f"upload://{upload.filename}",
                content=doc.content,
                doc_type=doc.doc_type,
                created_at=doc.created_at,
                metadata={**doc.metadata, "original_filename": upload.filename},
                version=doc.version,
            )
            added.append(_add_source(state, doc))
        finally:
            tmp_path.unlink(missing_ok=True)
    return {"added": added, "skipped": skipped}


@app.post("/api/ingest/path")
def ingest_path(req: PathIngestion, state: SessionState = Depends(get_session)) -> dict:
    path = Path(req.path).expanduser().resolve()
    if not path.exists():
        raise HTTPException(400, f"Path does not exist: {path}")
    added = []
    skipped = []
    if path.is_file():
        doc = ingestor.ingest_path(path)
        if doc is None:
            skipped.append({"name": str(path), "reason": "duplicate or empty"})
        else:
            added.append(_add_source(state, doc))
    else:
        for doc in ingestor.ingest_directory(path):
            added.append(_add_source(state, doc))
    return {"added": added, "skipped": skipped}


@app.post("/api/ingest/url")
def ingest_url(req: UrlIngestion, state: SessionState = Depends(get_session)) -> dict:
    if not (req.url.startswith("http://") or req.url.startswith("https://")):
        raise HTTPException(400, "URL must start with http:// or https://")
    try:
        with urllib.request.urlopen(req.url, timeout=15) as resp:
            content_type = resp.headers.get("Content-Type", "")
            raw = resp.read()
    except Exception as e:
        raise HTTPException(400, f"Fetch failed: {e}")
    text = raw.decode("utf-8", errors="replace")
    # Very basic HTML stripping if needed
    if "html" in content_type.lower():
        import re
        text = re.sub(r"<script[^>]*>.*?</script>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise HTTPException(400, "URL returned empty content")
    doc = Document(
        doc_id=f"url-{abs(hash(req.url)) % (10**12)}",
        source=req.url,
        content=text,
        doc_type="html" if "html" in content_type.lower() else "txt",
        created_at=datetime.now(timezone.utc),
        metadata={"fetched_from": req.url, "content_type": content_type},
        version=1,
    )
    added = _add_source(state, doc)
    return {"added": [added], "skipped": []}


@app.post("/api/ingest/text")
def ingest_text(req: TextIngestion, state: SessionState = Depends(get_session)) -> dict:
    if not req.content.strip():
        raise HTTPException(400, "Content is empty")
    title = req.title.strip() or "pasted-text"
    doc = Document(
        doc_id=f"text-{abs(hash(req.content)) % (10**12)}",
        source=f"text://{title}",
        content=req.content,
        doc_type="txt",
        created_at=datetime.now(timezone.utc),
        metadata={"title": title},
        version=1,
    )
    return {"added": [_add_source(state, doc)], "skipped": []}


@app.get("/api/sources")
def list_sources(state: SessionState = Depends(get_session)) -> dict:
    return {
        "sources": [
            {k: v for k, v in s.items() if k != "content"}  # don't send full text
            for s in state.sources
        ]
    }


@app.delete("/api/sources")
def clear_sources(state: SessionState = Depends(get_session)) -> dict:
    state.sources = []
    state.pipeline_dirty = True  # forces a rebuild on next query
    state.pipeline = None
    return {"ok": True}


# ---- Query ----

@app.post("/api/query")
def query(req: QueryRequest, state: SessionState = Depends(get_session)) -> dict:
    if not state.sources:
        raise HTTPException(400, "No documents indexed. Upload data first.")
    if not req.query.strip():
        raise HTTPException(400, "Empty query")
    pipeline = get_pipeline(state)
    answer = pipeline.answer(req.query)
    # Trace events for the UI
    events = []
    if isinstance(pipeline.tracer, InMemoryTracer):
        events = pipeline.tracer.events_for(answer.trace_id or "")
    record = {
        "query": req.query,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trace_id": answer.trace_id,
        "answer": {
            "text": answer.text,
            "refused": answer.refused,
            "refusal_reason": answer.refusal_reason,
            "confidence": answer.confidence,
            "citations": [
                {
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "timestamp": c.timestamp.isoformat(),
                }
                for c in answer.citations
            ],
        },
        "events": events,
    }
    state.history.append(record)
    state.history = state.history[-50:]  # cap
    return record


@app.get("/api/trace/{trace_id}")
def get_trace(trace_id: str, state: SessionState = Depends(get_session)) -> dict:
    pipeline = get_pipeline(state)
    events = []
    if isinstance(pipeline.tracer, InMemoryTracer):
        events = pipeline.tracer.events_for(trace_id)
    if not events:
        raise HTTPException(404, "trace not found")
    return {"trace_id": trace_id, "events": events}


@app.get("/api/history")
def get_history(state: SessionState = Depends(get_session)) -> dict:
    return {"history": state.history}


# ---------------- Static UI ----------------

if UI_DIST.exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

    @app.get("/")
    def index():
        index_html = UI_DIST / "index.html"
        if index_html.exists():
            return FileResponse(index_html)
        return JSONResponse({"error": "UI not built"}, status_code=404)

    # SPA fallback — anything not /api/* serves index.html
    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404)
        index_html = UI_DIST / "index.html"
        if index_html.exists():
            return FileResponse(index_html)
        raise HTTPException(404)
else:
    @app.get("/")
    def no_ui():
        return JSONResponse(
            {
                "message": "RAG Console API running. UI not built.",
                "build_ui": "cd ui && npm install && npm run build",
                "dev_ui": "cd ui && npm run dev (then open http://localhost:5173)",
                "api_docs": "/docs",
            }
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))
