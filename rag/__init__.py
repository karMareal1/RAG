"""A retrieval-augmented generation chatbot built on open-source components.

    PDF (digital or scanned)
        -> text extraction / OCR
        -> cleaning + page-aware chunking
        -> metadata tagging (doc type, pages, source id)
        -> MiniLM embeddings -> FAISS
        -> routed + filtered retrieval
        -> grounded prompt with [S#] citation tags
        -> Mistral-7B-Instruct (4-bit)
        -> answer + sources + confidence + chunk count
"""

from .config import SETTINGS, Settings
from .index import Embedder, VectorStore
from .ingest import Document, Page, load_document, load_documents
from .llm import BaseLLM, EchoLLM, MistralLLM, OllamaLLM, get_llm
from .metadata import DOC_TYPES, ChunkMetadata, classify_doc_type
from .pipeline import Answer, RAGPipeline, Source

__version__ = "1.0.0"

__all__ = [
    "SETTINGS",
    "Settings",
    "RAGPipeline",
    "Answer",
    "Source",
    "VectorStore",
    "Embedder",
    "ChunkMetadata",
    "DOC_TYPES",
    "classify_doc_type",
    "Document",
    "Page",
    "load_document",
    "load_documents",
    "get_llm",
    "BaseLLM",
    "EchoLLM",
    "MistralLLM",
    "OllamaLLM",
]
