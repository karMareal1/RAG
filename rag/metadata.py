"""Chunk metadata and the document-type classifier used for routing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Document taxonomy
# ---------------------------------------------------------------------------
# Each type carries (a) keyword evidence used at ingest time to tag a document
# and (b) a natural-language description that the query router embeds, so a
# question can be matched to a document type semantically.

DOC_TYPES: Dict[str, Dict[str, object]] = {
    "policy": {
        "description": (
            "company policy, employee handbook, code of conduct, HR rules, "
            "benefits, leave, vacation, remote work, expense and travel rules"
        ),
        "keywords": [
            "policy", "handbook", "employee", "code of conduct", "compliance",
            "eligibility", "shall", "must not", "pto", "leave", "benefits",
            "reimburse", "expense",
        ],
    },
    "financial_report": {
        "description": (
            "financial report, quarterly or annual earnings, revenue, margin, "
            "operating income, balance sheet, cash flow, guidance, EBITDA"
        ),
        "keywords": [
            "revenue", "ebitda", "gross margin", "fiscal", "quarter", "q1",
            "q2", "q3", "q4", "balance sheet", "cash flow", "operating income",
            "year-over-year", "guidance", "earnings",
        ],
    },
    "technical_manual": {
        "description": (
            "technical manual, product documentation, installation and setup "
            "guide, troubleshooting steps, specifications, maintenance"
        ),
        "keywords": [
            "installation", "troubleshoot", "specification", "voltage",
            "maintenance", "warranty", "step 1", "device", "firmware",
            "calibrat", "error code",
        ],
    },
    "research_paper": {
        "description": (
            "academic research paper, scientific study, abstract, methodology, "
            "experiments, results, related work, citations and references"
        ),
        "keywords": [
            "abstract", "we propose", "methodology", "dataset", "baseline",
            "et al", "references", "hypothesis", "experiment", "figure 1",
            "related work",
        ],
    },
    "contract": {
        "description": (
            "legal contract, agreement, terms and conditions, obligations of "
            "the parties, term and termination, liability, indemnity, governing law"
        ),
        "keywords": [
            "agreement", "hereby", "party", "parties", "termination",
            "indemnif", "governing law", "whereas", "liability", "clause",
            "effective date",
        ],
    },
    "invoice": {
        "description": (
            "invoice, bill, receipt, purchase order, amount due, line items, "
            "unit price, subtotal, tax, payment terms"
        ),
        "keywords": [
            "invoice", "amount due", "subtotal", "unit price", "bill to",
            "purchase order", "payment terms", "tax", "qty", "receipt",
        ],
    },
    "general": {
        "description": "general document with no strong domain signal",
        "keywords": [],
    },
}

DOC_TYPE_NAMES: List[str] = list(DOC_TYPES.keys())


def classify_doc_type(text: str, filename: str = "") -> str:
    """Keyword-evidence classifier run once per document at ingest time.

    Deliberately simple and inspectable: every hit is a whole-word/substring
    match, and the type with the most distinct hits wins.  Ties and empty
    evidence fall through to ``general``.
    """
    haystack = f"{filename}\n{text}".lower()
    scores: Dict[str, int] = {}
    for name, spec in DOC_TYPES.items():
        keywords: List[str] = spec["keywords"]  # type: ignore[assignment]
        if not keywords:
            continue
        hits = sum(1 for kw in keywords if kw in haystack)
        if hits:
            scores[name] = hits
    if not scores:
        return "general"
    best = max(scores.items(), key=lambda kv: kv[1])
    # Require at least two independent signals before committing to a type.
    return best[0] if best[1] >= 2 else "general"


def make_doc_id(filename: str, raw_bytes: Optional[bytes] = None) -> str:
    """Stable, human-readable identifier: slug + short content hash."""
    slug = re.sub(r"[^a-z0-9]+", "-", filename.lower()).strip("-")[:40]
    digest = hashlib.sha1(raw_bytes or filename.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}"


@dataclass
class ChunkMetadata:
    """Everything the retriever, the prompt builder and the UI need."""

    chunk_id: str
    doc_id: str
    source: str            # original filename
    doc_type: str          # one of DOC_TYPE_NAMES
    page_start: int
    page_end: int
    chunk_index: int
    n_words: int
    extraction: str        # "digital" | "ocr" | "hybrid"
    text: str = ""
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        pages = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        return f"{self.source}, {pages}"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "ChunkMetadata":
        return cls(**payload)  # type: ignore[arg-type]
