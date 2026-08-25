"""End-to-end tests for the RAG pipeline.

These run **offline**.  Downloading ``all-MiniLM-L6-v2`` or Mistral 7B needs
network and (for the LLM) a GPU, so the tests inject:

* ``HashingEmbedder`` - a deterministic bag-of-words encoder with the same
  interface and the same cosine-similarity semantics as the real one, and
* ``EchoLLM``          - the extractive stand-in from ``rag.llm``.

Everything else - extraction, OCR routing, cleaning, chunking, metadata
tagging, FAISS search, filtering, query routing, prompt assembly, citation
formatting, confidence scoring - is the real production code path.

Run:  python -m pytest tests -q      (or simply: python tests/test_pipeline.py)
"""

from __future__ import annotations

import hashlib
import re
import sys
import unittest
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import RAGPipeline, load_document  # noqa: E402
from rag.chunking import chunk_document  # noqa: E402
from rag.index import Embedder  # noqa: E402
from rag.ingest import clean_text  # noqa: E402
from rag.llm import EchoLLM  # noqa: E402
from rag.metadata import classify_doc_type  # noqa: E402
from rag.prompts import build_prompt  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
DIM = 512


class HashingEmbedder(Embedder):
    """Offline stand-in: hashed bag of words, L2-normalised.

    Real cosine geometry, no download.  Lexical rather than semantic, which is
    weaker than MiniLM but sufficient to prove the retrieval plumbing.
    """

    def __init__(self):
        super().__init__()
        self._dim = DIM

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                if len(word) < 3:
                    continue
                idx = int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % self._dim
                out[row, idx] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def build_pipeline() -> RAGPipeline:
    pipe = RAGPipeline(llm=EchoLLM(), embedder=HashingEmbedder())
    pipe.add_documents(sorted(str(p) for p in SAMPLES.glob("*.pdf")))
    return pipe


class TestIngestion(unittest.TestCase):
    def test_clean_text_repairs_hyphenation_and_page_numbers(self):
        raw = "the inter-\nnational team\n12\nshipped it"
        self.assertEqual(clean_text(raw), "the international team\nshipped it")

    def test_digital_pdf_uses_text_layer(self):
        doc = load_document(SAMPLES / "acme_employee_handbook.pdf")
        self.assertEqual(doc.extraction, "digital")
        self.assertEqual(doc.ocr_pages, [])
        self.assertIn("PTO", doc.full_text)

    def test_scanned_pdf_falls_back_to_ocr(self):
        doc = load_document(SAMPLES / "orbit_t9_thermostat_manual.pdf")
        self.assertEqual(doc.extraction, "ocr")
        self.assertEqual(doc.ocr_pages, [1, 2])
        self.assertIn("THERMOSTAT", doc.full_text.upper())

    def test_doc_type_classification(self):
        self.assertEqual(
            classify_doc_type(
                load_document(SAMPLES / "acme_employee_handbook.pdf").full_text
            ),
            "policy",
        )
        self.assertEqual(
            classify_doc_type(
                load_document(SAMPLES / "northwind_q3_financials.pdf").full_text
            ),
            "financial_report",
        )

    def test_unsupported_file_type_rejected(self):
        with self.assertRaises(ValueError):
            load_document(SAMPLES / "nope.docx")


class TestChunking(unittest.TestCase):
    def setUp(self):
        self.doc = load_document(SAMPLES / "acme_employee_handbook.pdf")
        self.chunks = chunk_document(self.doc)

    def test_chunks_are_produced_with_ids_and_pages(self):
        self.assertGreater(len(self.chunks), 1)
        self.assertEqual(len({c.chunk_id for c in self.chunks}), len(self.chunks))
        for c in self.chunks:
            self.assertGreaterEqual(c.page_start, 1)
            self.assertLessEqual(c.page_end, self.doc.n_pages)
            self.assertLessEqual(c.page_start, c.page_end)

    def test_chunks_overlap(self):
        first_tail = self.chunks[0].text.split()[-20:]
        second = self.chunks[1].text
        self.assertIn(" ".join(first_tail[:5]), second)

    def test_metadata_is_tagged(self):
        c = self.chunks[0]
        self.assertEqual(c.doc_type, "policy")
        self.assertEqual(c.source, "acme_employee_handbook.pdf")
        self.assertTrue(c.doc_id)
        self.assertIn("p", c.citation)


class TestRetrievalAndRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = build_pipeline()

    def test_index_populated_from_three_documents(self):
        self.assertGreater(self.pipe.store.size, 5)
        self.assertEqual(len(self.pipe.store.documents()), 3)
        self.assertEqual(
            set(self.pipe.store.doc_types()),
            {"policy", "financial_report", "technical_manual"},
        )

    def test_retrieval_returns_scored_chunks(self):
        hits, _, _ = self.pipe.retrieve("paid time off accrual", k=3)
        self.assertTrue(hits)
        self.assertLessEqual(len(hits), 3)
        scores = [s for _, s in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_explicit_doc_type_filter_is_respected(self):
        hits, _, _ = self.pipe.retrieve(
            "revenue", k=4, filter_doc_type="policy", auto_route=False
        )
        for chunk, _ in hits:
            self.assertEqual(chunk.doc_type, "policy")

    def test_router_picks_the_right_corpus(self):
        routed, score = self.pipe.store.route(
            "quarterly revenue and operating margin guidance", threshold=0.05
        )
        self.assertEqual(routed, "financial_report")
        self.assertGreater(score, 0.0)

    def test_no_index_returns_a_helpful_message(self):
        empty = RAGPipeline(llm=EchoLLM(), embedder=HashingEmbedder())
        self.assertIn("No documents", empty.answer("anything").answer)


class TestAnswerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = build_pipeline()

    def test_answer_shape(self):
        a = self.pipe.answer("How many PTO days do full-time employees accrue?")
        self.assertTrue(a.answer)
        self.assertGreater(a.chunks_used, 0)
        self.assertEqual(len(a.sources), a.chunks_used)
        self.assertGreaterEqual(a.confidence, 0.0)
        self.assertLessEqual(a.confidence, 1.0)
        for key in ("answer", "sources", "confidence", "chunks_used"):
            self.assertIn(key, a.to_dict())

    def test_sources_carry_citations(self):
        a = self.pipe.answer("What is the daily meal allowance for domestic travel?")
        self.assertTrue(a.sources)
        s = a.sources[0]
        self.assertTrue(s.tag.startswith("[S"))
        self.assertIn(".pdf", s.citation)
        self.assertTrue(s.snippet)

    def test_ocr_content_is_retrievable(self):
        a = self.pipe.answer("thermostat error code troubleshooting furnace")
        self.assertTrue(any(s.doc_type == "technical_manual" for s in a.sources))

    def test_off_corpus_question_scores_low(self):
        a = self.pipe.answer("Who won the 2019 World Series of baseball?")
        self.assertLess(a.confidence, 0.5)

    def test_prompt_contains_rules_context_and_question(self):
        hits, _, _ = self.pipe.retrieve("expense reports", k=2)
        prompt = build_prompt("When must expense reports be filed?", hits)
        self.assertIn("CONTEXT:", prompt)
        self.assertIn("QUESTION: When must expense reports be filed?", prompt)
        self.assertIn("[S1]", prompt)
        self.assertIn("Use ONLY the information inside the CONTEXT block", prompt)


class TestPersistence(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        import tempfile

        pipe = build_pipeline()
        with tempfile.TemporaryDirectory() as tmp:
            pipe.save(tmp)
            reloaded = RAGPipeline(llm=EchoLLM(), embedder=HashingEmbedder()).load(tmp)
            self.assertEqual(reloaded.store.size, pipe.store.size)
            self.assertEqual(
                reloaded.store.chunks[0].chunk_id, pipe.store.chunks[0].chunk_id
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
