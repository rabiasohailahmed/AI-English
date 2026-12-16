"""PDF text extraction (PyMuPDF), OCR for scanned pages, and context retrieval (BM25)."""
from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz  # type: ignore

from .text_utils import chunk_text, clean_text, join_pages

MIN_TEXT_CHARS = 25  # fewer characters than this on a page => treat as image-only


class PDFError(Exception):
    """User-presentable PDF problem."""


@dataclass
class PDFExtraction:
    title: str
    pages: list[str]
    page_count: int
    ocr_pages: list[int] = field(default_factory=list)
    unreadable_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return join_pages([clean_text(p, join_lines=True) for p in self.pages])


def _tesseract_ready(cmd: str) -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
        return True
    return shutil.which("tesseract") is not None


def _ocr_page(page, lang: str) -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=200, alpha=False, colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(img, lang=lang)


def extract_pdf(data: bytes, max_pages: int = 400, ocr: bool = True, ocr_lang: str = "eng",
                tesseract_cmd: str = "", progress: Optional[Callable[[int, int], None]] = None) -> PDFExtraction:
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFError("This file could not be opened as a PDF. It may be damaged, or it may not be a real PDF.") from exc
    try:
        if doc.needs_pass:
            raise PDFError("This PDF is password-protected. Please remove the password and upload it again.")
        if doc.page_count == 0:
            raise PDFError("This PDF has no pages.")
        warnings: list[str] = []
        total = doc.page_count
        n = min(total, max_pages)
        if total > max_pages:
            warnings.append(f"Only the first {max_pages} of {total} pages were read (MAX_PDF_PAGES limit).")

        tess = ocr and _tesseract_ready(tesseract_cmd)
        pages: list[str] = []
        ocr_pages: list[int] = []
        unreadable: list[int] = []
        ocr_failed = False
        for i in range(n):
            page = doc[i]
            text = page.get_text("text") or ""
            if len(text.strip()) < MIN_TEXT_CHARS and page.get_images():
                if tess and not ocr_failed:
                    try:
                        text = _ocr_page(page, ocr_lang)
                        ocr_pages.append(i + 1)
                    except Exception as exc:  # TesseractError, missing language data, ...
                        ocr_failed = True
                        warnings.append(f"OCR failed ({exc.__class__.__name__}): {str(exc)[:160]}. "
                                        "Check that the Tesseract language data is installed.")
                        unreadable.append(i + 1)
                else:
                    unreadable.append(i + 1)
            pages.append(text)
            if progress:
                progress(i + 1, n)

        if unreadable and not tess:
            warnings.append(
                f"{len(unreadable)} page(s) look like scanned images (e.g. page {unreadable[0]}) and cannot be read "
                "without OCR. Install Tesseract OCR and pytesseract (see README) to read scanned PDFs.")
        if ocr_pages:
            warnings.append(f"OCR was used on {len(ocr_pages)} scanned page(s). OCR can contain mistakes – "
                            "check unusual words against the page image.")
        if not any(p.strip() for p in pages):
            raise PDFError("No readable text was found in this PDF. " + (
                "It appears to be scanned, and OCR could not extract text from it." if tess else
                "It appears to be scanned. Install Tesseract OCR to enable reading scanned PDFs."))

        title = (doc.metadata or {}).get("title", "").strip()
        if not title:
            first = next((ln.strip() for p in pages for ln in p.splitlines() if ln.strip()), "")
            title = first[:80] if first else "PDF document"
        return PDFExtraction(title=title, pages=pages, page_count=n, ocr_pages=ocr_pages,
                             unreadable_pages=unreadable, warnings=warnings)
    finally:
        doc.close()


_STOP = set("the a an and or of to in on at is are was were be been it this that for with as by from "
            "but not have has had his her their its they them he she we you i our your which who what "
            "when where how can could would should will may might do does did so if than then there".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in _STOP]


class ContextIndex:
    """Tiny BM25 index over PDF/text chunks, used to give the AI relevant reference excerpts."""

    def __init__(self, text: str, chunk_size: int = 1000, overlap: int = 150):
        self.chunks = chunk_text(text, chunk_size, overlap)
        self._tf = [Counter(_tokens(c)) for c in self.chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 0.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def retrieve(self, query: str, k: int = 3, max_chars: int = 1800) -> list[str]:
        if not self.chunks:
            return []
        q = set(_tokens(query))
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    denom = f + 1.5 * (0.25 + 0.75 * self._len[i] / (self._avg or 1))
                    score += self._idf.get(t, 0) * f * 2.5 / denom
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        out, used = [], 0
        for _, i in scored[:k]:
            chunk = self.chunks[i]
            if used + len(chunk) > max_chars:
                chunk = chunk[: max(0, max_chars - used)]
            if chunk:
                out.append(chunk)
                used += len(chunk)
            if used >= max_chars:
                break
        return out
