"""Regenerate notebooks/rag_capstone_colab.ipynb from this file.

Keeping the notebook in a generator keeps its cells reviewable in git diffs.
Run:  python scripts/_build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "rag_capstone_colab.ipynb"

REPO = "https://github.com/karMareal1/RAG.git"

CELLS: list[tuple[str, str]] = [
    ("md", """# DocuChat — RAG Chatbot Capstone

An end-to-end retrieval-augmented generation chatbot built entirely from
open-source components.

| Stage | Component |
|---|---|
| Document processing | `pypdf` for digital text, **Tesseract OCR** for scanned pages |
| Metadata tagging | doc type, page range, source id, extraction method, chunk index |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Vector index | **FAISS** `IndexFlatIP` over L2-normalised vectors (exact cosine) |
| Routing | query &rarr; document-type classifier + metadata filter |
| Generation | **Mistral-7B-Instruct**, 4-bit NF4 via bitsandbytes |
| Interface | Gradio Blocks |

> **Runtime → Change runtime type → T4 GPU** before running the model cells.
> Everything up to and including retrieval also runs fine on CPU."""),

    ("md", "## 1. Environment"),
    ("code", """# OCR + PDF rasterisation system packages
!apt-get -qq update
!apt-get -qq install -y tesseract-ocr poppler-utils > /dev/null
!tesseract --version | head -1"""),

    ("code", """%pip install -q \\
    "sentence-transformers>=3.0" faiss-cpu pypdf pdfplumber pdf2image pytesseract \\
    "transformers>=4.44" accelerate bitsandbytes "gradio>=4.44" reportlab

# Colab preinstalls Pillow, and pip's resolution can leave it half-upgraded: new
# module files sitting next to an older PIL/_typing.py. That only surfaces much
# later, as "ImportError: cannot import name '_Ink' from 'PIL._typing'" during
# the first OCR call. Rewriting every PIL file in one pass keeps it consistent.
%pip install -q --force-reinstall --no-deps --no-cache-dir pillow

print("dependencies installed")"""),

    ("md", """> **If Colab shows a "RESTART SESSION" button after the cell above, click it**,
> then run the notebook again from the top. Pillow was just replaced on disk, and
> the already-running kernel is still holding the old copy. The second pass is
> quick — pip and the model cache both survive a restart."""),

    ("code", """import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM: %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
else:
    print("No GPU detected. Runtime -> Change runtime type -> T4 GPU.")"""),

    ("md", "## 2. Get the project code"),
    ("code", f"""import os, sys

if not os.path.exists("RAG"):
    !git clone -q {REPO}
%cd RAG
sys.path.insert(0, os.getcwd())
!ls"""),

    ("md", """## 3. Build the demo corpus

Three documents that exercise different branches of the pipeline: two
born-digital PDFs and one **image-only** PDF with no text layer, which forces
the OCR fallback."""),

    ("code", """!python scripts/make_sample_pdfs.py

from pypdf import PdfReader
for name in ["acme_employee_handbook.pdf", "northwind_q3_financials.pdf",
             "orbit_t9_thermostat_manual.pdf"]:
    r = PdfReader(f"data/samples/{name}")
    chars = len(r.pages[0].extract_text() or "")
    print(f"{name:42s} pages={len(r.pages)}  chars in text layer of p1={chars}")"""),

    ("md", """### The OCR decision

A page whose text layer yields fewer than `min_chars_for_digital` characters is
rasterised at 300 DPI and passed to Tesseract. The decision is made **per page**,
not per document, so a digital report with a few scanned exhibits is handled
correctly."""),

    ("code", """from rag.ingest import load_document

for name in ["acme_employee_handbook.pdf", "orbit_t9_thermostat_manual.pdf"]:
    doc = load_document(f"data/samples/{name}")
    print(f"{doc.source}\\n  doc_type   = {doc.doc_type}"
          f"\\n  extraction = {doc.extraction}   ocr_pages = {doc.ocr_pages}"
          f"\\n  preview    = {doc.pages[0].text[:110]!r}\\n")"""),

    ("md", "## 4. Chunking and metadata"),
    ("code", """from rag.chunking import chunk_document

doc = load_document("data/samples/acme_employee_handbook.pdf")
chunks = chunk_document(doc)
print(f"{len(chunks)} chunks\\n")
c = chunks[0]
for field, value in c.to_dict().items():
    if field == "text":
        value = value[:80] + " ..."
    print(f"  {field:12s} {value}")"""),

    ("md", """## 5. Embeddings + FAISS index

`all-MiniLM-L6-v2` produces 384-dimensional vectors. They are L2-normalised, so
inner product on a FAISS `IndexFlatIP` is exactly cosine similarity — no
approximation, and scores land in a range that is meaningful as a confidence
signal."""),

    ("code", """from rag import RAGPipeline
import glob

pipe = RAGPipeline()
summary = pipe.add_documents(sorted(glob.glob("data/samples/*.pdf")))

print(f"{summary['documents']} documents -> {pipe.store.size} chunks "
      f"in {summary['elapsed_s']}s\\n")
for d in pipe.store.documents():
    print(f"  {d['source']:42s} {d['doc_type']:18s} "
          f"{d['chunks']} chunks  ({d['extraction']})")"""),

    ("md", """### Retrieval, filtering and routing

Three retrieval modes, all exercised below:

1. **Unfiltered** — search the whole corpus.
2. **Explicit filter** — the user restricts the search to one document type.
3. **Auto-routing** — a short natural-language description of each document
   type is embedded once; the query is compared against those descriptions and
   the winner (above a threshold) becomes a metadata filter. Routing is a hint,
   not a hard constraint: if the filter starves the result set the pipeline
   retries unfiltered."""),

    ("code", """for q in ["What is the meal allowance for international travel?",
          "What was gross margin in Q3?",
          "How do I fix error code E2?"]:
    routed, score = pipe.store.route(q)
    hits, _, _ = pipe.retrieve(q, k=3)
    print(f"Q: {q}\\n   routed -> {routed} ({score:.2f})")
    for c, s in hits:
        print(f"     {s:.3f}  {c.source} p.{c.page_start}-{c.page_end} [{c.doc_type}]")
    print()"""),

    ("md", """## 6. Load Mistral 7B (4-bit)

`unsloth/mistral-7b-instruct-v0.3-bnb-4bit` is an ungated, pre-quantised mirror
of Mistral-7B-Instruct-v0.3, so no Hugging Face access request is needed. It
occupies roughly 4.5 GB of VRAM, which fits the free T4.

Set `HF_TOKEN` in the environment to use the official `mistralai/` repo instead;
the loader quantises it to NF4 on the fly."""),

    ("code", """from rag.llm import MistralLLM

llm = MistralLLM().load()
pipe._llm = llm
print("loaded:", llm.name)"""),

    ("md", """## 7. Ask questions

The full path: retrieve &rarr; build context &rarr; prompt &rarr; Mistral &rarr;
answer + sources + confidence + chunk count."""),

    ("code", """def ask(question, **kw):
    a = pipe.answer(question, **kw)
    print(f"Q: {question}\\n")
    print(a.answer, "\\n")
    print(f"confidence {a.confidence:.2f} | chunks_used {a.chunks_used} | "
          f"routed_to {a.routed_doc_type} | {a.latency_s:.1f}s")
    for s in a.sources:
        print(f"   {s.tag} {s.source} p.{s.page_start}-{s.page_end} "
              f"[{s.doc_type}] score={s.score:.2f}")
    print("-" * 88)
    return a

_ = ask("How many PTO days do full-time employees accrue each year, "
        "and how many can carry over?")"""),

    ("code", """_ = ask("What was Northwind's gross margin in Q3 FY2025 and how did it "
        "compare with a year earlier?")"""),

    ("code", """# This one can only be answered from the OCR'd, image-only manual.
_ = ask("What does error code E2 mean on the thermostat and how do I fix it?")"""),

    ("code", """# Grounding check: the corpus says nothing about parental leave.
_ = ask("What is the company's parental leave policy?")"""),

    ("md", """## 8. Evaluation

16 labelled questions across the three documents, plus three out-of-scope
questions that the system is expected to refuse."""),

    ("code", """!python scripts/evaluate.py --retrieval-only"""),

    ("md", """## 9. Launch the Gradio UI

`share=True` gives a public link that works from the Colab runtime."""),

    ("code", """import app as demo_app

demo_app.PIPELINE = pipe          # reuse the loaded model and index
demo_app.build_ui().queue().launch(share=True, debug=False)"""),

    ("md", """## Notes on performance

* **Indexing**: digital text extraction is effectively free (~2 ms/page); OCR at
  300 DPI costs roughly 4 s per page on a CPU core and completely dominates
  ingestion for scanned files. Embedding ~10 chunks takes about a second.
* **Retrieval**: sub-millisecond on a corpus of this size. `IndexFlatIP` is
  exhaustive, which is the right trade-off below ~100k chunks; beyond that,
  switch to `IndexIVFFlat` or HNSW.
* **Generation**: 4-bit Mistral 7B on a T4 produces roughly 10–18 tokens/s, so a
  250-token grounded answer takes on the order of 15–25 s. First call also pays
  a one-time ~2 minute model download and load."""),
]


def build() -> None:
    cells = []
    for kind, source in CELLS:
        lines = source.split("\n")
        payload = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": payload})
        else:
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": payload,
            })

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
