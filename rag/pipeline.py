"""The RAG pipeline: retrieval -> context -> prompt -> model -> answer + sources."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .chunking import chunk_documents
from .config import SETTINGS, Settings
from .index import Embedder, VectorStore
from .ingest import load_documents
from .llm import BaseLLM, get_llm
from .metadata import ChunkMetadata
from .prompts import build_prompt, format_history

log = logging.getLogger(__name__)


@dataclass
class Source:
    tag: str
    source: str
    doc_type: str
    page_start: int
    page_end: int
    score: float
    extraction: str
    snippet: str

    @property
    def citation(self) -> str:
        pages = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        return f"{self.tag} {self.source} ({pages})"


@dataclass
class Answer:
    answer: str
    sources: List[Source] = field(default_factory=list)
    confidence: float = 0.0
    chunks_used: int = 0
    routed_doc_type: Optional[str] = None
    route_score: float = 0.0
    latency_s: float = 0.0
    backend: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "answer": self.answer,
            "sources": [s.__dict__ for s in self.sources],
            "confidence": round(self.confidence, 3),
            "chunks_used": self.chunks_used,
            "routed_doc_type": self.routed_doc_type,
            "latency_s": round(self.latency_s, 2),
        }


NO_ANSWER = "The provided documents do not contain enough information to answer that."


class RAGPipeline:
    """End-to-end orchestrator. One instance owns the index and the LLM."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[BaseLLM] = None,
        embedder: Optional[Embedder] = None,
    ):
        self.settings = settings or SETTINGS
        self.store = VectorStore(embedder or Embedder(self.settings.embedding))
        self._llm = llm
        self.ingest_log: List[str] = []

    # -- model --------------------------------------------------------------

    @property
    def llm(self) -> BaseLLM:
        if self._llm is None:
            self._llm = get_llm(self.settings.llm.backend, self.settings.llm)
        return self._llm

    # -- ingestion ----------------------------------------------------------

    def add_documents(self, paths: Sequence[str | Path]) -> Dict[str, object]:
        t0 = time.time()
        docs, errors = load_documents(list(paths), self.settings.ocr)
        chunks = chunk_documents(docs, self.settings.chunking)
        added = self.store.add(chunks)

        summary = {
            "documents": len(docs),
            "chunks_added": added,
            "errors": errors,
            "elapsed_s": round(time.time() - t0, 2),
            "details": [
                {
                    "source": d.source,
                    "doc_type": d.doc_type,
                    "pages": d.n_pages,
                    "extraction": d.extraction,
                    "ocr_pages": d.ocr_pages,
                }
                for d in docs
            ],
        }
        for d in docs:
            note = (
                f"{d.source}: {d.n_pages} page(s), type={d.doc_type}, "
                f"extraction={d.extraction}"
            )
            if d.ocr_pages:
                note += f" (OCR on pages {d.ocr_pages})"
            self.ingest_log.append(note)
        for e in errors:
            self.ingest_log.append(f"ERROR {e}")
        return summary

    def reset(self) -> None:
        self.store.clear()
        self.ingest_log = []

    def save(self, directory: Optional[str | Path] = None) -> Path:
        return self.store.save(directory or self.settings.store_dir)

    def load(self, directory: Optional[str | Path] = None) -> "RAGPipeline":
        self.store = VectorStore.load(directory or self.settings.store_dir,
                                      self.store.embedder)
        return self

    # -- retrieval ----------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        filter_doc_type: Optional[str] = None,
        auto_route: Optional[bool] = None,
    ) -> Tuple[List[Tuple[ChunkMetadata, float]], Optional[str], float]:
        """Retrieve relevant chunks with optional filtering and routing."""
        cfg = self.settings.retrieval
        k = k or cfg.top_k
        auto_route = cfg.auto_route if auto_route is None else auto_route

        routed, route_score = None, 0.0
        if filter_doc_type in (None, "", "All documents") and auto_route:
            routed, route_score = self.store.route(query, cfg.route_threshold)

        active_filter = filter_doc_type if filter_doc_type not in (None, "", "All documents") else routed

        hits = self.store.search(
            query, k=k, filter_doc_type=active_filter, score_floor=cfg.score_floor
        )
        # Routing is a hint, not a hard constraint: if the filter starved the
        # result set, retry unfiltered rather than answering "I don't know".
        if not hits and active_filter and active_filter == routed:
            hits = self.store.search(query, k=k, score_floor=cfg.score_floor)
            routed = None
        return hits, routed, route_score

    # -- answering ----------------------------------------------------------

    def answer(
        self,
        query: str,
        k: Optional[int] = None,
        filter_doc_type: Optional[str] = None,
        auto_route: Optional[bool] = None,
        history: Optional[List[Tuple[str, str]]] = None,
    ) -> Answer:
        t0 = time.time()

        if self.store.size == 0:
            return Answer(
                answer="No documents are indexed yet. Upload a PDF to get started.",
                latency_s=time.time() - t0,
                backend=getattr(self._llm, "name", "not loaded"),
            )

        retrieved, routed, route_score = self.retrieve(query, k, filter_doc_type, auto_route)

        # Step 2 - handle empty results before doing any expensive work.
        if not retrieved:
            return Answer(
                answer=NO_ANSWER,
                confidence=0.0,
                chunks_used=0,
                routed_doc_type=routed,
                route_score=route_score,
                latency_s=time.time() - t0,
                backend=getattr(self._llm, "name", "not loaded"),
            )

        history_text = format_history(history) if history else ""
        prompt = build_prompt(query, retrieved, history_text)
        raw = self.llm.generate(prompt)
        text = _tidy(raw)

        sources = [
            Source(
                tag=f"[S{i}]",
                source=c.source,
                doc_type=c.doc_type,
                page_start=c.page_start,
                page_end=c.page_end,
                score=round(score, 3),
                extraction=c.extraction,
                snippet=_snippet(c.text),
            )
            for i, (c, score) in enumerate(retrieved, start=1)
        ]

        avg_score = sum(s for _, s in retrieved) / len(retrieved)
        confidence = _calibrate(avg_score, retrieved, text)

        return Answer(
            answer=text,
            sources=sources,
            confidence=confidence,
            chunks_used=len(retrieved),
            routed_doc_type=routed,
            route_score=route_score,
            latency_s=time.time() - t0,
            backend=self.llm.name,
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _snippet(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _tidy(text: str) -> str:
    text = text.strip()
    for prefix in ("ANSWER:", "Answer:", "ANSWER"):
        if text.startswith(prefix):
            text = text[len(prefix):].lstrip(": ").strip()
    return text or NO_ANSWER


def _calibrate(avg_score: float, retrieved, answer_text: str) -> float:
    """Confidence = mean retrieval similarity, adjusted by two cheap signals.

    * The top hit matters more than the tail, so we blend mean and max.
    * An answer that cites nothing, or explicitly abstains, is capped low.
    """
    top = max(s for _, s in retrieved)
    blended = 0.6 * avg_score + 0.4 * top
    if answer_text.strip().startswith(NO_ANSWER[:40]):
        return round(min(blended, 0.15), 3)
    if "[S" not in answer_text:
        blended *= 0.8
    return round(max(0.0, min(1.0, blended)), 3)
