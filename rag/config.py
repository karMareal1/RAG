"""Central configuration for the RAG capstone.

Everything tunable lives here so the notebook, the CLI and the Gradio app all
share one source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
STORE_DIR = DATA_DIR / "store"


@dataclass
class EmbeddingConfig:
    """Open-source sentence-transformers encoder."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize: bool = True  # required for cosine similarity via inner product


@dataclass
class ChunkConfig:
    """Word-based chunking with overlap, kept page-aware."""

    # 140 words is roughly 185 word-piece tokens, which stays inside the
    # 256-token window of all-MiniLM-L6-v2.  Anything much larger is silently
    # truncated by the encoder, so the tail of the chunk would be indexed as if
    # it did not exist.
    chunk_size: int = 140        # words per chunk
    chunk_overlap: int = 35      # words of overlap between neighbours
    min_chunk_words: int = 25    # drop fragments smaller than this


@dataclass
class OCRConfig:
    """Scanned-document handling."""

    enabled: bool = True
    dpi: int = 300
    language: str = "eng"
    # Tesseract page-segmentation mode. 6 = "assume a single uniform block of
    # text", which keeps line order intact on the kind of fixed-width, indented
    # layouts (spec tables, error-code lists) that the default mode 3 splits
    # into columns and then reorders.
    psm: int = 6
    # If a page yields fewer than this many characters from the digital text
    # layer, we treat it as scanned and fall back to OCR.
    min_chars_for_digital: int = 120


@dataclass
class LLMConfig:
    """Open-source Mistral 7B, 4-bit quantised so it fits a free Colab T4."""

    # Pre-quantised, ungated mirror of Mistral-7B-Instruct-v0.3.  No Hugging
    # Face access request needed, and it loads in ~4.5 GB of VRAM.
    model_id: str = "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
    # Official repo, used automatically when HF_TOKEN is set and the user has
    # accepted the licence.
    gated_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3"
    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    # "auto" -> transformers if a GPU is present, else the echo backend.
    backend: str = os.environ.get("RAG_LLM_BACKEND", "auto")


@dataclass
class RetrievalConfig:
    top_k: int = 4
    # Chunks below this cosine score never make it into the context window.
    score_floor: float = 0.15
    # Automatically infer a document type from the query and filter on it.
    auto_route: bool = True
    # Only trust auto-routing when the query matches a type this strongly.
    route_threshold: float = 0.30


@dataclass
class Settings:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    store_dir: Path = STORE_DIR


SETTINGS = Settings()
