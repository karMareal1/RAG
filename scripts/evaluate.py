"""A small evaluation harness for the sample corpus.

Measures three things that actually matter for a RAG demo:

* **Hit@k**            - did the correct source document appear in the top-k
                         retrieved chunks?
* **Routing accuracy** - did the query router pick the right document type?
* **Abstention**       - on questions the corpus cannot answer, does the system
                         stay quiet instead of inventing something?

Run:  python scripts/evaluate.py                  # full pipeline
      python scripts/evaluate.py --retrieval-only # skip the LLM (fast, no GPU)
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import RAGPipeline  # noqa: E402
from rag.config import SAMPLES_DIR  # noqa: E402

HANDBOOK = "acme_employee_handbook.pdf"
FINANCE = "northwind_q3_financials.pdf"
MANUAL = "orbit_t9_thermostat_manual.pdf"

# (question, expected source file, expected doc type)
CASES = [
    ("How many PTO days do full-time employees accrue each year?", HANDBOOK, "policy"),
    ("How much unused PTO can carry over to the next year?", HANDBOOK, "policy"),
    ("Which days are employees expected to be in the office?", HANDBOOK, "policy"),
    ("What is the daily meal allowance for international travel?", HANDBOOK, "policy"),
    ("How soon must an expense report be filed after a trip?", HANDBOOK, "policy"),
    ("What is the gift limit before it must be disclosed to compliance?", HANDBOOK, "policy"),
    ("What was total revenue in Q3 fiscal 2025?", FINANCE, "financial_report"),
    ("What was the gross margin for the quarter?", FINANCE, "financial_report"),
    ("How much did the company spend on research and development?", FINANCE, "financial_report"),
    ("What is the revenue guidance for the fourth quarter?", FINANCE, "financial_report"),
    ("How many customers have annual recurring revenue above 100,000 dollars?",
     FINANCE, "financial_report"),
    ("What does error code E2 mean?", MANUAL, "technical_manual"),
    ("What voltage does the thermostat require?", MANUAL, "technical_manual"),
    ("How long is the warranty on the thermostat?", MANUAL, "technical_manual"),
    ("How often should the air filter be replaced?", MANUAL, "technical_manual"),
    ("What do I do if there is no C wire?", MANUAL, "technical_manual"),
]

# Questions the corpus genuinely cannot answer.
OUT_OF_SCOPE = [
    "Who is the chief executive officer of Acme Robotics?",
    "What is the company's parental leave policy?",
    "Who won the 2019 World Series?",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--offline-embedder", action="store_true",
                        help="use the hashing stub from tests/ instead of "
                             "downloading MiniLM (smoke-test only)")
    args = parser.parse_args()

    embedder = None
    if args.offline_embedder:
        sys.path.insert(0, str(ROOT / "tests"))
        from test_pipeline import HashingEmbedder

        embedder = HashingEmbedder()

    pipe = RAGPipeline(embedder=embedder)
    if args.backend:
        pipe.settings.llm.backend = args.backend
    t0 = time.time()
    summary = pipe.add_documents(sorted(str(p) for p in SAMPLES_DIR.glob("*.pdf")))
    print(f"Indexed {summary['documents']} documents / {pipe.store.size} chunks "
          f"in {summary['elapsed_s']}s\n")

    hits = routed_ok = 0
    top1 = 0
    latencies, confidences = [], []

    print(f"{'#':>2}  {'hit@k':<6} {'route':<8} {'conf':<6} question")
    print("-" * 92)
    for i, (question, want_source, want_type) in enumerate(CASES, 1):
        t = time.time()
        retrieved, routed, _ = pipe.retrieve(question, k=args.k)
        sources = [c.source for c, _ in retrieved]
        hit = want_source in sources
        first = bool(sources) and sources[0] == want_source
        route_ok = routed == want_type

        hits += hit
        top1 += first
        routed_ok += route_ok

        conf = ""
        if not args.retrieval_only:
            ans = pipe.answer(question, k=args.k)
            latencies.append(ans.latency_s)
            confidences.append(ans.confidence)
            conf = f"{ans.confidence:.2f}"
        else:
            latencies.append(time.time() - t)

        print(f"{i:>2}  {'yes' if hit else 'NO':<6} "
              f"{(routed or '-'):<8.8} {conf:<6} {question[:60]}")

    n = len(CASES)
    print("\n" + "=" * 92)
    print(f"Hit@{args.k} (correct document retrieved) : {hits}/{n} = {hits/n:.0%}")
    print(f"Top-1 chunk from correct document      : {top1}/{n} = {top1/n:.0%}")
    print(f"Routing accuracy                       : {routed_ok}/{n} = {routed_ok/n:.0%}")
    print(f"Median latency                         : {statistics.median(latencies):.2f}s")
    if confidences:
        print(f"Mean confidence (answerable)           : "
              f"{statistics.mean(confidences):.2f}")

    if not args.retrieval_only:
        print("\nOut-of-scope questions (system should abstain):")
        for q in OUT_OF_SCOPE:
            a = pipe.answer(q, k=args.k)
            abstained = "do not contain enough information" in a.answer.lower()
            print(f"  [{'abstained' if abstained else 'ANSWERED '}] "
                  f"conf={a.confidence:.2f}  {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
