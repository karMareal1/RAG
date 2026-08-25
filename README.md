# DocuChat — a RAG chatbot over digital *and* scanned PDFs

A complete retrieval-augmented generation pipeline built from open-source parts:
Tesseract for OCR, `sentence-transformers` for embeddings, FAISS for the vector
index, **Mistral-7B-Instruct** (4-bit) for generation, and Gradio for the UI.
Every answer comes back with cited sources, a confidence score and the number of
chunks it was built from.

![DocuChat UI](assets/03-answer-policy.png)

---

## What it does

| Stage | Implementation |
|---|---|
| **Document processing** | `pypdf` reads the text layer; any page yielding fewer than 120 characters is rasterised at 300 DPI and passed to **Tesseract**. The decision is per page, so a digital report with scanned exhibits is handled correctly. Text is de-hyphenated, de-ligatured and stripped of bare page-number lines. |
| **Metadata tagging** | Every chunk carries `doc_id`, `source`, `doc_type`, `page_start`, `page_end`, `chunk_index`, `n_words` and `extraction` (`digital`/`ocr`). Page ranges are exact because each word keeps a back-pointer to its page. |
| **Embeddings & indexing** | `sentence-transformers/all-MiniLM-L6-v2`, L2-normalised, stored in a FAISS `IndexFlatIP` — inner product on unit vectors is exactly cosine similarity, so scores are directly usable as a confidence signal. |
| **Routing & filtering** | Each document type has a short natural-language description that is embedded once. A query is compared against those descriptions; a confident match becomes a metadata filter. Routing is a *hint* — if the filter starves the result set, the pipeline retries across the whole corpus. |
| **Smart prompting** | The context block tags each passage `[S1]…[Sk]` with its source, type, page range and relevance score. The instruction forbids outside knowledge, requires `[S#]` citations and specifies an exact abstention string. |
| **Open-source LLM** | Mistral-7B-Instruct-v0.3 in 4-bit NF4 via `bitsandbytes` (~4.5 GB VRAM, fits a free Colab T4). An Ollama backend and a no-model `echo` backend are also included. |
| **UI** | Gradio Blocks: upload, live corpus table, chat history, per-answer confidence/chunk-count/routing metrics, and an expandable source panel showing the exact retrieved passages. |

---

## Quick start

### Colab (recommended — this is where Mistral 7B runs)

Open `notebooks/rag_capstone_colab.ipynb`, set **Runtime → Change runtime type →
T4 GPU**, and run all cells. The last cell launches the Gradio UI with a public
link.

### Local

```bash
# system dependencies for OCR
sudo apt-get install -y tesseract-ocr poppler-utils    # macOS: brew install tesseract poppler

pip install -r requirements.txt
python scripts/make_sample_pdfs.py     # build the demo corpus
python app.py --preload-samples        # http://localhost:7860
```

Without a GPU, `app.py` falls back to the `echo` backend, which is
retrieval-only: it surfaces the matching passages with their citations but does
not synthesise prose. Everything else — OCR, chunking, indexing, routing,
sources, confidence — behaves identically. Use `--backend ollama` with
`ollama pull mistral:7b` for a local generative run on CPU/Metal.

---

## Layout

```
app.py                      Gradio UI
rag/
  config.py                 all tunables in one place
  ingest.py                 PDF text extraction + OCR fallback + cleaning
  chunking.py               page-aware, overlapping chunks
  metadata.py               ChunkMetadata + document-type taxonomy
  index.py                  embeddings, FAISS store, filtering, routing
  prompts.py                grounded prompt with [S#] citation tags
  llm.py                    Mistral 4-bit / Ollama / echo backends
  pipeline.py               retrieve -> context -> prompt -> model -> answer
scripts/
  make_sample_pdfs.py       generates the demo corpus (incl. an image-only PDF)
  evaluate.py               hit@k, routing accuracy, abstention
  screenshot_ui.py          headless screenshots of the running app
notebooks/
  rag_capstone_colab.ipynb  the submission notebook
tests/test_pipeline.py      19 offline tests over the real code path
```

---

## The response object

```python
from rag import RAGPipeline

pipe = RAGPipeline()
pipe.add_documents(["data/samples/acme_employee_handbook.pdf"])

answer = pipe.answer("How many PTO days do full-time employees accrue?")
answer.answer          # grounded text with [S1]-style citations
answer.sources         # [Source(tag='[S1]', source=..., page_start=1, score=0.61, ...)]
answer.confidence      # 0.0 - 1.0
answer.chunks_used     # int
answer.routed_doc_type # 'policy' | None
```

Confidence blends the mean and maximum retrieval similarity (`0.6·mean +
0.4·max`), then caps the value when the model abstains or returns no citation —
so "the model made something up with weak evidence" and "the model correctly
declined" do not look the same to the user.

---

## Evaluation

```bash
python scripts/evaluate.py
```

16 labelled questions spread across the three sample documents, plus three
questions the corpus cannot answer. Reports hit@k, top-1 accuracy, routing
accuracy, median latency and whether the system abstained when it should have.

---

## Tests

```bash
python -m pytest tests -q          # or: python tests/test_pipeline.py
```

The suite runs **offline**. It injects a deterministic hashing encoder in place
of MiniLM and the `echo` backend in place of Mistral; extraction, OCR, chunking,
metadata, FAISS search, filtering, routing, prompt assembly, citation formatting
and confidence scoring are all the real production code. Note that the hashing
stub is lexical rather than semantic, so query routing is expected to score
poorly under the stub and well under MiniLM — `scripts/evaluate.py` without
`--offline-embedder` is the honest routing measurement.

---

## Known limits

* `IndexFlatIP` is exhaustive. That is the right call below roughly 100k chunks;
  past that, switch to `IndexIVFFlat` or HNSW.
* OCR confuses `1`/`l` and `0`/`O` on low-contrast scans (the sample manual's
  `E1` is read as `El`), which hurts exact-string lookups. A digit-aware
  post-pass, or `--psm` tuning per document, mitigates it.
* The document-type classifier is keyword-based. It is fast and inspectable, but
  a genuinely mixed document (a contract with a financial schedule attached)
  gets one label for the whole file.
* Conversation history is passed to the model but *not* used to rewrite the
  retrieval query, so a follow-up like "and for international?" retrieves on
  those words alone.
