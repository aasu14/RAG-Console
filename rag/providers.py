"""Provider registry.

A declarative catalog of providers (LLM and embedding). Each entry describes
the credential fields the UI should render and how to validate them. The
server reads this to render dynamic forms; the user fills them in once,
they're stored per-session, and then any pipeline built for that session
uses those credentials.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


FieldType = Literal["text", "password", "url", "select"]


@dataclass(frozen=True)
class ProviderField:
    """One credential or config field a provider needs."""
    key: str
    label: str
    type: FieldType
    required: bool = True
    placeholder: str = ""
    default: str = ""
    options: list[str] = field(default_factory=list)  # for select
    help: str = ""


@dataclass(frozen=True)
class ProviderSpec:
    """One provider available for either LLM or embedding role."""
    id: str                                # registry key, e.g. "openai"
    label: str                              # human label
    kind: Literal["llm", "embedder"]
    fields: list[ProviderField]
    requires_package: str | None = None     # pip package name, for status check
    description: str = ""


LLM_PROVIDERS: dict[str, ProviderSpec] = {
    "mock": ProviderSpec(
        id="mock",
        label="Mock LLM (for testing — no API key needed)",
        kind="llm",
        fields=[],
        description="Deterministic extractive mock. Useful for verifying the pipeline wiring without API costs.",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic (Claude)",
        kind="llm",
        requires_package="anthropic",
        fields=[
            ProviderField("api_key", "API key", "password", placeholder="sk-ant-..."),
            ProviderField(
                "model", "Model", "select",
                default="claude-opus-4-7",
                options=["claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5-20251001"],
            ),
        ],
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        kind="llm",
        requires_package="openai",
        fields=[
            ProviderField("api_key", "API key", "password", placeholder="sk-..."),
            ProviderField(
                "model", "Model", "select",
                default="gpt-4o-mini",
                options=["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
            ),
            ProviderField(
                "base_url", "Base URL (optional)", "url",
                required=False,
                placeholder="https://api.openai.com/v1",
                help="For OpenAI-compatible endpoints like local Ollama, vLLM, etc.",
            ),
        ],
    ),
    "azure_openai": ProviderSpec(
        id="azure_openai",
        label="Azure OpenAI",
        kind="llm",
        requires_package="openai",
        fields=[
            ProviderField("api_key", "API key", "password"),
            ProviderField("endpoint", "Endpoint", "url", placeholder="https://your-resource.openai.azure.com"),
            ProviderField("deployment", "Deployment name", "text", placeholder="gpt-4o"),
            ProviderField("api_version", "API version", "text", default="2024-02-01", required=False),
        ],
    ),
}


EMBEDDER_PROVIDERS: dict[str, ProviderSpec] = {
    "hash": ProviderSpec(
        id="hash",
        label="Hash embedder (for testing — no API key needed)",
        kind="embedder",
        fields=[
            ProviderField("dim", "Dimensions", "text", default="64", required=False),
        ],
        description="Deterministic local embedder. Quality is poor; use for wiring tests only.",
    ),
    "sentence_transformers": ProviderSpec(
        id="sentence_transformers",
        label="Sentence Transformers (local, free)",
        kind="embedder",
        requires_package="sentence_transformers",
        fields=[
            ProviderField(
                "model", "Model", "select",
                default="sentence-transformers/all-MiniLM-L6-v2",
                options=[
                    "sentence-transformers/all-MiniLM-L6-v2",
                    "sentence-transformers/all-mpnet-base-v2",
                    "BAAI/bge-small-en-v1.5",
                    "BAAI/bge-large-en-v1.5",
                ],
            ),
        ],
        description="Runs locally on CPU/GPU. First use downloads the model (~100MB-1GB).",
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI embeddings",
        kind="embedder",
        requires_package="openai",
        fields=[
            ProviderField("api_key", "API key", "password", placeholder="sk-..."),
            ProviderField(
                "model", "Model", "select",
                default="text-embedding-3-small",
                options=["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
            ),
            ProviderField("base_url", "Base URL (optional)", "url", required=False),
        ],
    ),
    "azure_openai": ProviderSpec(
        id="azure_openai",
        label="Azure OpenAI embeddings",
        kind="embedder",
        requires_package="openai",
        fields=[
            ProviderField("api_key", "API key", "password"),
            ProviderField("endpoint", "Endpoint", "url"),
            ProviderField("deployment", "Deployment name", "text"),
            ProviderField("api_version", "API version", "text", default="2024-02-01", required=False),
            ProviderField("dim", "Dimensions", "text", default="1536", required=False),
        ],
    ),
    "voyage": ProviderSpec(
        id="voyage",
        label="Voyage AI (Anthropic-recommended)",
        kind="embedder",
        requires_package="voyageai",
        fields=[
            ProviderField("api_key", "API key", "password"),
            ProviderField(
                "model", "Model", "select",
                default="voyage-3",
                options=["voyage-3", "voyage-3-lite", "voyage-large-2"],
            ),
        ],
    ),
}


def provider_catalog() -> dict[str, list[dict]]:
    """Serialized catalog used by the UI."""
    def _ser(p: ProviderSpec) -> dict:
        return {
            "id": p.id,
            "label": p.label,
            "kind": p.kind,
            "description": p.description,
            "requires_package": p.requires_package,
            "fields": [
                {
                    "key": f.key, "label": f.label, "type": f.type,
                    "required": f.required, "placeholder": f.placeholder,
                    "default": f.default, "options": f.options, "help": f.help,
                }
                for f in p.fields
            ],
        }
    return {
        "llm": [_ser(p) for p in LLM_PROVIDERS.values()],
        "embedder": [_ser(p) for p in EMBEDDER_PROVIDERS.values()],
    }
