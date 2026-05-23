"""LLM backends.

- MockLLM: deterministic, used for tests.
- AnthropicLLM: Claude via the Anthropic SDK.
- OpenAILLM: GPT models via the OpenAI SDK.
- AzureOpenAILLM: GPT models via Azure OpenAI.
"""
from __future__ import annotations

import os
import re
from typing import Any

from ..interfaces import LLM


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CHUNK_HEADER = re.compile(r"^\[([A-Za-z0-9_:\-\.]+)\][^\n]*$", re.MULTILINE)

_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "into",
    "and", "or", "but", "not", "no", "do", "does", "did", "doing", "done",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "have", "has", "had", "can", "could", "would", "should", "may", "might",
    "about", "tell", "me", "you", "your", "my", "our", "us", "we", "i",
    "explain", "describe", "give", "list",
})


def _content_terms(text: str, min_len: int = 3) -> set[str]:
    return {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]+", text)
        if len(t) >= min_len and t.lower() not in _STOPWORDS
    }


class MockLLM(LLM):
    """Extractive mock LLM for tests."""

    def generate(self, prompt, context, max_tokens=512, temperature=0.0):
        m = re.search(r"Question: (.+?)\nAnswer:", prompt, re.DOTALL)
        query = m.group(1).strip() if m else ""
        q_terms = _content_terms(query)
        chunks = self._parse_chunks(prompt)
        if not chunks or not q_terms:
            return "[INSUFFICIENT_EVIDENCE]"
        cited_sentences = []
        for chunk_id, text in chunks:
            for sent in _SENT_SPLIT.split(text):
                if q_terms & _content_terms(sent):
                    cited_sentences.append(f"{sent.strip()} [{chunk_id}]")
                    if len(cited_sentences) >= 3:
                        break
            if len(cited_sentences) >= 3:
                break
        if not cited_sentences:
            return "[INSUFFICIENT_EVIDENCE]"
        return " ".join(cited_sentences)

    @staticmethod
    def _parse_chunks(prompt):
        result = []
        current_id = None
        current_text = []
        for line in prompt.splitlines():
            m = _CHUNK_HEADER.match(line)
            if m:
                if current_id:
                    result.append((current_id, " ".join(current_text).strip()))
                current_id = m.group(1)
                current_text = []
            elif current_id is not None:
                if line.startswith("Question: "):
                    break
                current_text.append(line)
        if current_id:
            result.append((current_id, " ".join(current_text).strip()))
        return result


class AnthropicLLM(LLM):  # pragma: no cover
    """Production wrapper around the Anthropic SDK."""

    def __init__(self, model="claude-opus-4-7", api_key=None):
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError("anthropic not installed. pip install anthropic") from e
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("Anthropic API key not provided")
        self._client: Any = Anthropic(api_key=key)
        self.model = model

    def generate(self, prompt, context, max_tokens=512, temperature=0.0):
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = []
        for block in resp.content:
            if hasattr(block, "text"):
                parts.append(block.text)
        return "".join(parts)


class OpenAILLM(LLM):  # pragma: no cover
    """Wrapper around the OpenAI Chat Completions API."""

    def __init__(self, model="gpt-4o-mini", api_key=None, base_url=None):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai not installed. pip install openai") from e
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OpenAI API key not provided")
        kwargs: dict[str, Any] = {"api_key": key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client: Any = OpenAI(**kwargs)
        self.model = model

    def generate(self, prompt, context, max_tokens=512, temperature=0.0):
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


class AzureOpenAILLM(LLM):  # pragma: no cover
    """Azure OpenAI Chat Completions. Uses deployment as the model identifier."""

    def __init__(self, api_key, endpoint, deployment, api_version="2024-02-01"):
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise ImportError("openai not installed. pip install openai") from e
        self._client: Any = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )
        self.deployment = deployment

    def generate(self, prompt, context, max_tokens=512, temperature=0.0):
        resp = self._client.chat.completions.create(
            model=self.deployment,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
