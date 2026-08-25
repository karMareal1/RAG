"""Embeddings + FAISS vector store, with metadata filtering and query routing.

Design notes
------------
* Embeddings come from ``sentence-transformers/all-MiniLM-L6-v2`` (open source,
  384-dim, CPU-friendly).  Vectors are L2-normalised, so FAISS
  ``IndexFlatIP`` (inner product) gives exact cosine similarity in [-1, 1].
* Filtering is done by over-fetching from FAISS and then rejecting chunks whose
  metadata does not match.  ``IndexFlatIP`` is exact, so over-fetching is the
  correct way to keep recall while filtering.
* Routing embeds a short natural-language description of each document type and
  compares the query against those, so "what was Q3 revenue?" routes to
  ``financial_report`` without any hand-written rules on the query side.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import EmbeddingConfig, RetrievalConfig, SETTINGS
from .metadata import DOC_TYPES, ChunkMetadata

log = logging.getLogger(__name__)


class Embedder:
    """Lazy singleton-ish wrapper around a sentence-transformers model."""

    def __init__(self, cfg: Optional[EmbeddingConfig] = None):
        self.cfg = cfg or SETTINGS.embedding
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedding model %s", self.cfg.model_name)
            self._model = SentenceTransformer(self.cfg.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        vecs = self.model.encode(
            list(texts),
            batch_size=self.cfg.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize,
            show_progress_bar=show_progress,
        )
        return np.asarray(vecs, dtype="float32")


class VectorStore:
    """FAISS index + parallel list of :class:`ChunkMetadata`."""

    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder or Embedder()
        self.chunks: List[ChunkMetadata] = []
        self._index = None
        self._route_names: List[str] = []
        self._route_vecs: Optional[np.ndarray] = None

    # -- construction -------------------------------------------------------

    def _new_index(self):
        import faiss

        return faiss.IndexFlatIP(self.embedder.dim)

    @property
    def index(self):
        if self._index is None:
            self._index = self._new_index()
        return self._index

    def add(self, chunks: List[ChunkMetadata], show_progress: bool = False) -> int:
        if not chunks:
            return 0
        known = {c.chunk_id for c in self.chunks}
        fresh = [c for c in chunks if c.chunk_id not in known]
        if not fresh:
            return 0
        vecs = self.embedder.encode([c.text for c in fresh], show_progress)
        self.index.add(vecs)
        self.chunks.extend(fresh)
        return len(fresh)

    def clear(self) -> None:
        self.chunks = []
        self._index = None

    # -- stats --------------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.chunks)

    def doc_types(self) -> List[str]:
        return sorted({c.doc_type for c in self.chunks})

    def documents(self) -> List[Dict[str, object]]:
        seen: Dict[str, Dict[str, object]] = {}
        for c in self.chunks:
            entry = seen.setdefault(
                c.doc_id,
                {
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "doc_type": c.doc_type,
                    "chunks": 0,
                    "pages": 0,
                    "extraction": c.extraction,
                },
            )
            entry["chunks"] = int(entry["chunks"]) + 1
            entry["pages"] = max(int(entry["pages"]), c.page_end)
            if c.extraction == "ocr":
                entry["extraction"] = "ocr" if entry["extraction"] in ("ocr", "") else "hybrid"
        return list(seen.values())

    # -- routing ------------------------------------------------------------

    def _ensure_route_vectors(self) -> None:
        present = self.doc_types()
        if self._route_vecs is not None and self._route_names == present:
            return
        if not present:
            self._route_names, self._route_vecs = [], None
            return
        descriptions = [
            f"{name.replace('_', ' ')}: {DOC_TYPES.get(name, {}).get('description', name)}"
            for name in present
        ]
        self._route_names = present
        self._route_vecs = self.embedder.encode(descriptions)

    def route(self, query: str, threshold: float = 0.30) -> Tuple[Optional[str], float]:
        """Guess which document type a query is about.

        Returns ``(doc_type, score)``; ``doc_type`` is ``None`` when no type is
        a confident enough match, in which case we search everything.
        """
        self._ensure_route_vectors()
        if self._route_vecs is None or len(self._route_names) < 2:
            return None, 0.0
        qv = self.embedder.encode([query])[0]
        sims = self._route_vecs @ qv
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score < threshold:
            return None, score
        return self._route_names[best], score

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 4,
        filter_doc_type: Optional[str] = None,
        filter_doc_ids: Optional[Sequence[str]] = None,
        score_floor: float = 0.0,
    ) -> List[Tuple[ChunkMetadata, float]]:
        if self.size == 0:
            return []

        filtering = bool(filter_doc_type or filter_doc_ids)
        fetch = min(self.size, max(k * 8, k) if filtering else k)
        qv = self.embedder.encode([query])
        scores, ids = self.index.search(qv, fetch)

        hits: List[Tuple[ChunkMetadata, float]] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if filter_doc_type and chunk.doc_type != filter_doc_type:
                continue
            if filter_doc_ids and chunk.doc_id not in filter_doc_ids:
                continue
            if float(score) < score_floor:
                continue
            hits.append((chunk, float(score)))
            if len(hits) >= k:
                break
        return hits

    # -- persistence --------------------------------------------------------

    def save(self, directory: str | Path) -> Path:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False),
            encoding="utf-8",
        )
        (directory / "manifest.json").write_text(
            json.dumps(
                {
                    "embedding_model": self.embedder.cfg.model_name,
                    "dim": self.embedder.dim,
                    "n_chunks": self.size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path, embedder: Optional[Embedder] = None) -> "VectorStore":
        import faiss

        directory = Path(directory)
        store = cls(embedder)
        store._index = faiss.read_index(str(directory / "index.faiss"))
        payload = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        store.chunks = [ChunkMetadata.from_dict(p) for p in payload]
        return store


def retrieval_defaults() -> RetrievalConfig:
    return SETTINGS.retrieval
