"""Steps 5-6: Constrained generation + citation-backed outputs.

Step 5: We pass the model a prompt that explicitly tells it to use ONLY
the provided context. Temperature is forced to 0. The prompt instructs
the model to write "[INSUFFICIENT_EVIDENCE]" if it cannot answer from
context — this signal is checked by the fallback gate (step 7).

Step 6: We post-process the output to extract claim-citation pairs.
The model is instructed to inline citations as [chunk_id] tags. We
validate every claim has at least one valid citation; uncited claims
are stripped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .interfaces import Answer, Citation, LLM, ScoredChunk


CONSTRAINED_PROMPT = """\
You are answering a question using ONLY the provided context. Follow these rules strictly:

1. If the context does not contain enough information to answer, respond with exactly: [INSUFFICIENT_EVIDENCE]
2. Do not use any knowledge outside the provided context.
3. For every factual claim in your answer, cite the supporting chunk inline as [chunk_id].
4. Do not invent chunk IDs. Only cite IDs from the context below.
5. Keep the answer concise. Prefer direct quotes when precision matters.

Context:
{context_block}

Question: {query}

Answer:"""


# Matches [some_chunk_id] — chunk IDs in this codebase are alphanumeric, ":", and "v"
CITATION_RE = re.compile(r"\[([A-Za-z0-9_:\-\.]+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class GenerationOutput:
    """Raw LLM output paired with extracted citations."""
    text: str
    citations: list[Citation]
    insufficient_evidence: bool


class ConstrainedGenerator:
    """Wraps an LLM with refusal-aware, citation-enforcing prompting."""

    def __init__(
        self,
        llm: LLM,
        max_context_chunks: int = 8,
        max_tokens: int = 512,
        strip_uncited: bool = True,
    ) -> None:
        self.llm = llm
        self.max_context_chunks = max_context_chunks
        self.max_tokens = max_tokens
        self.strip_uncited = strip_uncited

    def generate(self, query: str, chunks: list[ScoredChunk]) -> GenerationOutput:
        chunks = chunks[: self.max_context_chunks]
        if not chunks:
            return GenerationOutput(
                text="[INSUFFICIENT_EVIDENCE]", citations=[], insufficient_evidence=True
            )

        context_block = self._format_context(chunks)
        prompt = CONSTRAINED_PROMPT.format(context_block=context_block, query=query)
        raw = self.llm.generate(
            prompt=prompt,
            context=[c.chunk.text for c in chunks],
            max_tokens=self.max_tokens,
            temperature=0.0,
        ).strip()

        if "[INSUFFICIENT_EVIDENCE]" in raw:
            return GenerationOutput(text=raw, citations=[], insufficient_evidence=True)

        # Build chunk_id -> Citation map for validation
        valid_ids = {sc.chunk.chunk_id: sc.chunk for sc in chunks}
        cited_ids: set[str] = set()
        cleaned_sentences: list[str] = []

        for sentence in SENTENCE_SPLIT_RE.split(raw):
            if not sentence.strip():
                continue
            ids_in_sentence = CITATION_RE.findall(sentence)
            valid_in_sentence = [cid for cid in ids_in_sentence if cid in valid_ids]
            if valid_in_sentence:
                cited_ids.update(valid_in_sentence)
                cleaned_sentences.append(sentence)
            elif not self.strip_uncited:
                cleaned_sentences.append(sentence)
            # else: silently drop — uncited claims are the highest hallucination risk

        final_text = " ".join(cleaned_sentences).strip()
        if not final_text:
            return GenerationOutput(
                text="[INSUFFICIENT_EVIDENCE]", citations=[], insufficient_evidence=True
            )

        citations = [
            Citation(
                doc_id=valid_ids[cid].doc_id,
                source=valid_ids[cid].source,
                page=valid_ids[cid].page,
                chunk_id=cid,
                timestamp=valid_ids[cid].created_at,
            )
            for cid in cited_ids
        ]
        return GenerationOutput(
            text=final_text, citations=citations, insufficient_evidence=False
        )

    @staticmethod
    def _format_context(chunks: list[ScoredChunk]) -> str:
        lines = []
        for sc in chunks:
            page_info = f", page {sc.chunk.page}" if sc.chunk.page is not None else ""
            lines.append(
                f"[{sc.chunk.chunk_id}] (source: {sc.chunk.source}{page_info})\n{sc.chunk.text}"
            )
        return "\n\n".join(lines)


def to_answer(
    output: GenerationOutput, confidence: float, trace_id: str | None = None
) -> Answer:
    """Convert generator output to a finalized Answer."""
    if output.insufficient_evidence:
        return Answer(
            text="",
            citations=[],
            confidence=confidence,
            refused=True,
            refusal_reason="Model reported insufficient evidence in context",
            trace_id=trace_id,
        )
    return Answer(
        text=output.text,
        citations=output.citations,
        confidence=confidence,
        refused=False,
        trace_id=trace_id,
    )
