"""Gradio front end for the RAG capstone chatbot.

    python app.py                 # auto-detects GPU -> Mistral 7B 4-bit
    python app.py --backend echo  # no model, retrieval-only (CPU demo)
    python app.py --share         # public link (used in Colab)
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr

from rag import SETTINGS, RAGPipeline
from rag.config import SAMPLES_DIR
from rag.metadata import DOC_TYPES

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag.app")

ALL = "All documents"

PIPELINE: Optional[RAGPipeline] = None


def _compat(component, **kwargs):
    """Instantiate a Gradio component, dropping kwargs this version dropped.

    Gradio 4, 5 and 6 differ on a handful of arguments (``Chatbot(type=...)``
    and ``show_copy_button`` are the usual casualties).  Filtering against the
    real signature keeps one file working across all three, which matters
    because Colab pins a different release than a local install.
    """
    import inspect

    try:
        allowed = set(inspect.signature(component.__init__).parameters)
    except (TypeError, ValueError):  # pragma: no cover
        return component(**kwargs)
    return component(**{k: v for k, v in kwargs.items() if k in allowed})


def _chatbot(**kwargs):
    """Gradio 4/5 need ``type="messages"``; Gradio 6 made it the only mode."""
    return _compat(gr.Chatbot, type="messages", **kwargs)


def pipeline() -> RAGPipeline:
    global PIPELINE
    if PIPELINE is None:
        PIPELINE = RAGPipeline()
    return PIPELINE


# ---------------------------------------------------------------------------
# rendering helpers
# ---------------------------------------------------------------------------

CSS = """
.gradio-container {max-width: 1280px !important;}
#brand h1 {margin-bottom: 2px; font-size: 1.6rem;}
#brand p {margin-top: 0; opacity: .72; font-size: .92rem;}
.metric-row {display:flex; gap:10px; flex-wrap:wrap; margin: 2px 0 8px;}
.metric {border:1px solid var(--border-color-primary); border-radius:10px;
         padding:7px 12px; font-size:.82rem; line-height:1.25;}
.metric b {display:block; font-size:1.02rem; font-weight:650;}
.bar {height:8px; border-radius:99px; background:var(--border-color-primary);
      overflow:hidden; margin-top:6px;}
.bar > span {display:block; height:100%; border-radius:99px;}
.src {border:1px solid var(--border-color-primary); border-radius:10px;
      padding:10px 13px; margin-bottom:9px;}
.src .hd {font-size:.82rem; opacity:.75; margin-bottom:5px;}
.src .tag {font-weight:700; opacity:1;}
.src .txt {font-size:.88rem; line-height:1.45;}
.pill {display:inline-block; border:1px solid var(--border-color-primary);
       border-radius:99px; padding:1px 9px; font-size:.72rem; margin-left:6px;}
"""

EMPTY_SOURCES = (
    "<div style='opacity:.6;font-size:.9rem;padding:6px 2px'>"
    "Sources for the most recent answer will appear here.</div>"
)


def _confidence_colour(value: float) -> str:
    if value >= 0.50:
        return "#2e9e5b"
    if value >= 0.30:
        return "#d69220"
    return "#c4443a"


def render_metrics(answer) -> str:
    conf = answer.confidence
    colour = _confidence_colour(conf)
    label = "high" if conf >= 0.5 else "moderate" if conf >= 0.3 else "low"
    route = answer.routed_doc_type or "all documents"
    return f"""
<div class="metric-row">
  <div class="metric" style="min-width:170px">Confidence
    <b style="color:{colour}">{conf:.2f} &middot; {label}</b>
    <div class="bar"><span style="width:{min(max(conf,0.02),1.0)*100:.0f}%;
         background:{colour}"></span></div>
  </div>
  <div class="metric">Chunks used<b>{answer.chunks_used}</b></div>
  <div class="metric">Routed to<b>{html.escape(str(route)).replace('_',' ')}</b></div>
  <div class="metric">Latency<b>{answer.latency_s:.1f}s</b></div>
</div>"""


def render_sources(answer) -> str:
    if not answer.sources:
        return EMPTY_SOURCES
    out = []
    for s in answer.sources:
        ocr = '<span class="pill">OCR</span>' if s.extraction == "ocr" else ""
        pages = (
            f"p. {s.page_start}"
            if s.page_start == s.page_end
            else f"pp. {s.page_start}–{s.page_end}"
        )
        out.append(
            f"""<div class="src">
  <div class="hd"><span class="tag">{html.escape(s.tag)}</span>
    {html.escape(s.source)} &middot; {pages}
    <span class="pill">{html.escape(s.doc_type.replace('_',' '))}</span>
    <span class="pill">score {s.score:.2f}</span>{ocr}</div>
  <div class="txt">{html.escape(s.snippet)}</div>
</div>"""
        )
    return "\n".join(out)


def render_status() -> str:
    p = pipeline()
    if p.store.size == 0:
        return ("<div class='metric-row'><div class='metric'>Index empty"
                "<b>upload a PDF to begin</b></div></div>")
    docs = p.store.documents()
    ocr_docs = sum(1 for d in docs if d["extraction"] in ("ocr", "hybrid"))
    return f"""
<div class="metric-row">
  <div class="metric">Documents<b>{len(docs)}</b></div>
  <div class="metric">Chunks indexed<b>{p.store.size}</b></div>
  <div class="metric">Types<b>{len(p.store.doc_types())}</b></div>
  <div class="metric">OCR'd<b>{ocr_docs}</b></div>
</div>"""


def doc_table() -> List[List[str]]:
    return [
        [d["source"], str(d["doc_type"]).replace("_", " "), str(d["pages"]),
         str(d["chunks"]), str(d["extraction"])]
        for d in pipeline().store.documents()
    ]


def type_choices() -> List[str]:
    return [ALL] + [t.replace("_", " ") for t in pipeline().store.doc_types()]


def _denorm(choice: str) -> Optional[str]:
    if not choice or choice == ALL:
        return None
    return choice.replace(" ", "_")


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------

def _index(paths: List[str]):
    summary = pipeline().add_documents(paths)
    lines = []
    for d in summary["details"]:
        extra = f" · OCR on pages {d['ocr_pages']}" if d["ocr_pages"] else ""
        lines.append(
            f"**{d['source']}** — {d['pages']} page(s), "
            f"type `{d['doc_type']}`, extraction `{d['extraction']}`{extra}"
        )
    for e in summary["errors"]:
        lines.append(f"⚠️ {e}")
    lines.append(
        f"\nIndexed **{summary['chunks_added']}** new chunk(s) "
        f"in {summary['elapsed_s']}s."
    )
    return (
        "\n\n".join(lines),
        render_status(),
        gr.update(value=doc_table()),
        gr.update(choices=type_choices(), value=ALL),
    )


def on_upload(files):
    if not files:
        return ("No files selected.", render_status(), gr.update(),
                gr.update(choices=type_choices()))
    paths = [f if isinstance(f, str) else f.name for f in files]
    return _index(paths)


def on_load_samples():
    paths = sorted(str(p) for p in SAMPLES_DIR.glob("*.pdf"))
    if not paths:
        return ("No sample PDFs found. Run `python scripts/make_sample_pdfs.py` first.",
                render_status(), gr.update(), gr.update(choices=type_choices()))
    return _index(paths)


def on_clear_index():
    pipeline().reset()
    return ("Index cleared.", render_status(), gr.update(value=[]),
            gr.update(choices=[ALL], value=ALL))


def on_ask(message: str, chat: List[dict], doc_type: str, k: int, auto_route: bool):
    message = (message or "").strip()
    if not message:
        return chat, "", gr.update(), gr.update()

    history: List[Tuple[str, str]] = []
    for i in range(0, len(chat) - 1, 2):
        if chat[i].get("role") == "user" and chat[i + 1].get("role") == "assistant":
            history.append((chat[i]["content"], chat[i + 1]["content"]))

    answer = pipeline().answer(
        message,
        k=int(k),
        filter_doc_type=_denorm(doc_type),
        auto_route=auto_route,
        history=history,
    )

    body = answer.answer
    if answer.sources:
        body += "\n\n<sub>" + " · ".join(s.citation for s in answer.sources) + "</sub>"

    chat = list(chat) + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": body},
    ]
    return chat, "", render_metrics(answer), render_sources(answer)


def on_clear_chat():
    return [], "", "", EMPTY_SOURCES


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------

EXAMPLES = [
    "How many PTO days do full-time employees accrue each year?",
    "What is the daily meal allowance for international travel?",
    "What was Northwind's gross margin in Q3 FY2025, and how did it change?",
    "What revenue guidance did the company give for Q4?",
    "What does error code E2 mean on the thermostat, and how do I fix it?",
    "How long is the thermostat warranty?",
]


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="DocuChat RAG", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.HTML(
            "<div id='brand'><h1>DocuChat</h1>"
            "<p>Ask questions across your PDFs — digital or scanned. "
            "Every answer is grounded in retrieved passages and cites its sources."
            "</p></div>"
        )

        with gr.Row():
            # ---------------- left: corpus ----------------
            with gr.Column(scale=4):
                gr.Markdown("### Documents")
                uploader = gr.File(
                    label="Upload PDFs (scanned files are OCR'd automatically)",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                    height=130,
                )
                with gr.Row():
                    sample_btn = gr.Button("Load sample documents", size="sm")
                    clear_btn = gr.Button("Clear index", size="sm", variant="stop")

                status = gr.HTML(render_status())
                table = _compat(
                    gr.Dataframe,
                    headers=["File", "Type", "Pgs", "Chunks", "Mode"],
                    datatype=["str"] * 5,
                    value=doc_table(),
                    interactive=False,
                    wrap=True,
                    row_count=(0, "dynamic"),
                    column_widths=["40%", "23%", "9%", "13%", "15%"],
                    label="Indexed corpus",
                )
                with gr.Accordion("Ingestion details", open=False):
                    ingest_log = gr.Markdown("")

                with gr.Accordion("Retrieval settings", open=False):
                    type_filter = gr.Dropdown(
                        choices=type_choices(),
                        value=ALL,
                        label="Restrict to document type",
                    )
                    auto_route = gr.Checkbox(
                        value=True,
                        label="Auto-route queries by document type",
                        info="Infers the likely document type from the question "
                             "and filters on it. Falls back to the full corpus "
                             "if the filter finds nothing.",
                    )
                    topk = gr.Slider(
                        1, 10, value=SETTINGS.retrieval.top_k, step=1,
                        label="Chunks to retrieve (top-k)",
                    )
                    gr.Markdown(
                        "<sub>Known document types: "
                        + ", ".join(f"`{t}`" for t in DOC_TYPES)
                        + "</sub>"
                    )

            # ---------------- right: chat ----------------
            with gr.Column(scale=7):
                chat = _chatbot(
                    label="Conversation",
                    height=460,
                    show_copy_button=True,
                )
                with gr.Row():
                    question = gr.Textbox(
                        placeholder="Ask something about the indexed documents…",
                        show_label=False,
                        scale=8,
                        autofocus=True,
                    )
                    ask = gr.Button("Ask", variant="primary", scale=1)
                    reset = gr.Button("Clear", scale=1)

                metrics = gr.HTML("")
                with gr.Accordion("Sources", open=True):
                    sources = gr.HTML(EMPTY_SOURCES)

                gr.Examples(examples=EXAMPLES, inputs=question, label="Try one")

        # ---------------- wiring ----------------
        ingest_outputs = [ingest_log, status, table, type_filter]
        uploader.upload(on_upload, [uploader], ingest_outputs)
        sample_btn.click(on_load_samples, None, ingest_outputs)
        clear_btn.click(on_clear_index, None, ingest_outputs)

        ask_inputs = [question, chat, type_filter, topk, auto_route]
        ask_outputs = [chat, question, metrics, sources]
        ask.click(on_ask, ask_inputs, ask_outputs)
        question.submit(on_ask, ask_inputs, ask_outputs)
        reset.click(on_clear_chat, None, ask_outputs)

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DocuChat RAG demo")
    parser.add_argument("--backend", default=None,
                        choices=["auto", "transformers", "ollama", "echo"],
                        help="LLM backend (default: auto)")
    parser.add_argument("--share", action="store_true", help="create a public link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--preload-samples", action="store_true",
                        help="index data/samples/*.pdf at startup")
    parser.add_argument("--index-dir", default=None,
                        help="load a previously saved FAISS index")
    args = parser.parse_args()

    if args.backend:
        SETTINGS.llm.backend = args.backend
        os.environ["RAG_LLM_BACKEND"] = args.backend

    if args.index_dir and Path(args.index_dir).exists():
        pipeline().load(args.index_dir)
        log.info("loaded index from %s (%d chunks)", args.index_dir, pipeline().store.size)
    elif args.preload_samples:
        log.info("indexing sample documents ...")
        pipeline().add_documents(sorted(str(p) for p in SAMPLES_DIR.glob("*.pdf")))

    build_ui().queue().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
