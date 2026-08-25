"""Launch the Gradio app and capture screenshots into assets/.

Used to sanity-check the UI in headless environments and to produce images for
the write-up.  By default it runs with the ``echo`` backend so no GPU is
needed; pass ``--backend transformers`` on a GPU box to capture real
Mistral 7B answers.

Run:  python scripts/screenshot_ui.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as demo_app  # noqa: E402
from rag import SETTINGS  # noqa: E402
from rag.config import SAMPLES_DIR  # noqa: E402

ASSETS = ROOT / "assets"
SHOTS = [
    ("01-empty-state.png", None),
    ("02-corpus-indexed.png", None),
    ("03-answer-policy.png", "How many PTO days do full-time employees accrue each year?"),
    ("04-answer-ocr.png", "What does error code E2 mean on the thermostat, and how do I fix it?"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="echo")
    parser.add_argument("--port", type=int, default=7871)
    parser.add_argument("--offline-embedder", action="store_true",
                        help="use the hashing stub instead of downloading MiniLM")
    args = parser.parse_args()

    logging.disable(logging.INFO)
    SETTINGS.llm.backend = args.backend

    if args.offline_embedder:
        sys.path.insert(0, str(ROOT / "tests"))
        from test_pipeline import HashingEmbedder  # noqa: E402
        from rag import RAGPipeline
        from rag.llm import get_llm

        demo_app.PIPELINE = RAGPipeline(
            llm=get_llm(args.backend), embedder=HashingEmbedder()
        )

    ui = demo_app.build_ui().queue()
    threading.Thread(
        target=lambda: ui.launch(server_port=args.port, share=False,
                                 prevent_thread_lock=True, quiet=True),
        daemon=True,
    ).start()
    time.sleep(6)

    from playwright.sync_api import sync_playwright

    ASSETS.mkdir(exist_ok=True)
    url = f"http://127.0.0.1:{args.port}"
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000},
                                device_scale_factor=2)
        page.goto(url, wait_until="networkidle")
        page.wait_for_timeout(2500)
        page.screenshot(path=str(ASSETS / SHOTS[0][0]))

        page.get_by_role("button", name="Load sample documents").click()
        page.wait_for_timeout(20000)
        page.screenshot(path=str(ASSETS / SHOTS[1][0]))

        for name, question in SHOTS[2:]:
            box = page.get_by_placeholder("Ask something about the indexed")
            box.click()
            box.fill(question)
            page.get_by_role("button", name="Ask", exact=True).click()
            page.wait_for_timeout(25000)
            page.screenshot(path=str(ASSETS / name))

        browser.close()

    for name, _ in SHOTS:
        p = ASSETS / name
        print(f"  {'ok ' if p.exists() else 'MISSING'} {name}"
              f"{f'  ({p.stat().st_size // 1024} KB)' if p.exists() else ''}")
    print(f"\nsample dir: {SAMPLES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
