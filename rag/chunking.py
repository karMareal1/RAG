"""Page-aware chunking.

Chunks are built from the concatenated document text but every word keeps a
back-pointer to the page it came from, so each chunk can report a true
``page_start``/``page_end`` range even when it straddles a page break.  That is
what makes the citations in the final answer trustworthy.
"""

from __future__ import annotations

from typing import List, Optional

from .config import ChunkConfig, SETTINGS
from .ingest import Document
from .metadata import ChunkMetadata


def chunk_document(doc: Document, cfg: Optional[ChunkConfig] = None) -> List[ChunkMetadata]:
    cfg = cfg or SETTINGS.chunking
    if cfg.chunk_overlap >= cfg.chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words: List[str] = []
    word_pages: List[int] = []
    for page in doc.pages:
        page_words = page.text.split()
        words.extend(page_words)
        word_pages.extend([page.number] * len(page_words))

    if not words:
        return []

    step = cfg.chunk_size - cfg.chunk_overlap
    chunks: List[ChunkMetadata] = []
    index = 0
    start = 0
    while start < len(words):
        end = min(start + cfg.chunk_size, len(words))
        window = words[start:end]
        if len(window) >= cfg.min_chunk_words or not chunks:
            pages = word_pages[start:end]
            chunks.append(
                ChunkMetadata(
                    chunk_id=f"{doc.doc_id}::c{index:04d}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    doc_type=doc.doc_type,
                    page_start=min(pages),
                    page_end=max(pages),
                    chunk_index=index,
                    n_words=len(window),
                    extraction=doc.pages[min(pages) - 1].extraction
                    if 0 < min(pages) <= len(doc.pages)
                    else doc.extraction,
                    text=" ".join(window),
                )
            )
            index += 1
        if end == len(words):
            break
        start += step
    return chunks


def chunk_documents(docs: List[Document], cfg: Optional[ChunkConfig] = None
                    ) -> List[ChunkMetadata]:
    out: List[ChunkMetadata] = []
    for doc in docs:
        out.extend(chunk_document(doc, cfg))
    return out
