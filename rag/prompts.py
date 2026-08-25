"""Prompt construction: context blocks and the grounded answering instruction."""

from __future__ import annotations

from typing import List, Tuple

from .metadata import ChunkMetadata

SYSTEM_RULES = """You are a document analyst. You answer strictly from the excerpts provided.

Rules:
1. Use ONLY the information inside the CONTEXT block. Do not use outside knowledge.
2. Cite every claim with the bracketed source tag it came from, e.g. [S1] or [S2].
3. If several excerpts support a claim, cite each one: [S1][S3].
4. If the CONTEXT does not contain the answer, reply exactly:
   "The provided documents do not contain enough information to answer that."
   Do not guess and do not apologise at length.
5. Be concise and specific. Prefer exact figures, dates and names from the text.
6. Never invent page numbers, document names or source tags."""


def format_context(chunks: List[Tuple[ChunkMetadata, float]]) -> str:
    """Render retrieved chunks as tagged, attributable blocks."""
    blocks = []
    for i, (chunk, score) in enumerate(chunks, start=1):
        pages = (
            f"page {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pages {chunk.page_start}-{chunk.page_end}"
        )
        header = (
            f"[S{i}] source: {chunk.source} | type: {chunk.doc_type} | "
            f"{pages} | relevance: {score:.2f}"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, chunks: List[Tuple[ChunkMetadata, float]],
                 history: str = "") -> str:
    context = format_context(chunks)
    history_block = f"\nCONVERSATION SO FAR:\n{history}\n" if history else ""
    return (
        f"{SYSTEM_RULES}\n"
        f"{history_block}\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER (grounded in the context, with [S#] citations):"
    )


def format_history(turns: List[Tuple[str, str]], max_turns: int = 3) -> str:
    """Compact recent turns so follow-up questions stay coherent."""
    recent = turns[-max_turns:]
    lines = []
    for user, assistant in recent:
        lines.append(f"User: {user}")
        lines.append(f"Assistant: {assistant[:400]}")
    return "\n".join(lines)
