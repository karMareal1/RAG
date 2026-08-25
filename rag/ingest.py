"""Document processing: digital PDF extraction with an OCR fallback.

The rule we apply per page:

    text layer has >= ocr.min_chars_for_digital characters  -> use it
    otherwise                                               -> rasterise + OCR

That per-page decision (rather than per-document) matters for the common real
world case of a born-digital report with a few scanned exhibits stapled on the
end.  A document that used both paths is tagged ``extraction="hybrid"``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .config import OCRConfig, SETTINGS
from .metadata import classify_doc_type, make_doc_id

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


@dataclass
class Page:
    number: int          # 1-indexed
    text: str
    extraction: str      # "digital" | "ocr"


@dataclass
class Document:
    doc_id: str
    source: str
    path: str
    doc_type: str
    pages: List[Page]
    extraction: str      # "digital" | "ocr" | "hybrid"

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)

    @property
    def ocr_pages(self) -> List[int]:
        return [p.number for p in self.pages if p.extraction == "ocr"]


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t ]{2,}")
_PAGE_NUM_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}\s*(of\s*\d{1,4})?\s*$", re.I)


def clean_text(raw: str) -> str:
    """Normalise whitespace, repair hyphenation, drop bare page-number lines."""
    if not raw:
        return ""
    text = raw
    for bad, good in _LIGATURES.items():
        text = text.replace(bad, good)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # "inter-\nnal" -> "internal"
    lines = [ln.rstrip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not _PAGE_NUM_LINE.match(ln)]
    text = "\n".join(lines)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _extract_digital_pages(path: Path) -> List[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out: List[str] = []
    for page in reader.pages:
        try:
            out.append(page.extract_text() or "")
        except Exception as exc:  # pragma: no cover - malformed PDFs
            log.warning("text extraction failed on a page of %s: %s", path.name, exc)
            out.append("")
    return out


def _ocr_pages(path: Path, page_numbers: List[int], cfg: OCRConfig) -> dict:
    """OCR only the pages we actually need.  Returns {page_number: text}."""
    if not page_numbers:
        return {}
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError as exc:  # pragma: no cover
        log.warning("OCR dependencies unavailable (%s); skipping OCR", exc)
        return {}

    results = {}
    for number in page_numbers:
        try:
            images = convert_from_path(
                str(path), dpi=cfg.dpi, first_page=number, last_page=number
            )
            if not images:
                continue
            results[number] = pytesseract.image_to_string(
                images[0], lang=cfg.language, config=f"--psm {cfg.psm}"
            )
        except Exception as exc:  # pragma: no cover - tesseract/poppler missing
            log.warning("OCR failed on %s page %s: %s", path.name, number, exc)
    return results


def load_pdf(path: Path, cfg: Optional[OCRConfig] = None) -> List[Page]:
    cfg = cfg or SETTINGS.ocr
    digital = _extract_digital_pages(path)

    needs_ocr = [
        i + 1
        for i, txt in enumerate(digital)
        if len(clean_text(txt)) < cfg.min_chars_for_digital
    ]
    ocr_text = _ocr_pages(path, needs_ocr, cfg) if (cfg.enabled and needs_ocr) else {}

    pages: List[Page] = []
    for i, raw in enumerate(digital):
        number = i + 1
        cleaned = clean_text(raw)
        if number in ocr_text:
            ocr_cleaned = clean_text(ocr_text[number])
            # Only accept OCR if it actually recovered more text.
            if len(ocr_cleaned) > len(cleaned):
                pages.append(Page(number, ocr_cleaned, "ocr"))
                continue
        pages.append(Page(number, cleaned, "digital"))
    return pages


def load_plaintext(path: Path) -> List[Page]:
    text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
    # Treat ~3000 characters as a notional page so citations stay meaningful.
    size = 3000
    if len(text) <= size:
        return [Page(1, text, "digital")]
    return [
        Page(i + 1, text[i * size : (i + 1) * size], "digital")
        for i in range((len(text) + size - 1) // size)
    ]


def load_document(path: str | Path, cfg: Optional[OCRConfig] = None) -> Document:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{path.suffix}'. Supported: "
            + ", ".join(sorted(SUPPORTED_SUFFIXES))
        )

    pages = load_pdf(path, cfg) if path.suffix.lower() == ".pdf" else load_plaintext(path)
    pages = [p for p in pages if p.text.strip()]
    if not pages:
        raise ValueError(
            f"No text could be extracted from '{path.name}'. If it is a scan, "
            "check that Tesseract and Poppler are installed."
        )

    modes = {p.extraction for p in pages}
    extraction = modes.pop() if len(modes) == 1 else "hybrid"

    full_text = "\n".join(p.text for p in pages)
    doc_id = make_doc_id(path.name, path.read_bytes())
    return Document(
        doc_id=doc_id,
        source=path.name,
        path=str(path),
        doc_type=classify_doc_type(full_text[:20000], path.name),
        pages=pages,
        extraction=extraction,
    )


def load_documents(paths: List[str | Path], cfg: Optional[OCRConfig] = None
                   ) -> Tuple[List[Document], List[str]]:
    """Load many documents, collecting per-file errors instead of raising."""
    docs, errors = [], []
    for p in paths:
        try:
            docs.append(load_document(p, cfg))
        except Exception as exc:
            errors.append(f"{Path(p).name}: {exc}")
    return docs, errors
