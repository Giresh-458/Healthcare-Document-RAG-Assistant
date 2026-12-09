"""Extract text from PDF pages with optional OCR fallback."""
import os
import re
from typing import Dict, List

import pymupdf as fitz

from app.config import OCR_ENABLED
from app.ocr import extract_text_from_image

PDF_MAGIC = b"%PDF-"


def sanitize_filename(value: str, max_length: int = 128) -> str:
    """Return a filesystem-safe basename; raise ValueError if nothing usable remains.

    Directory components are dropped and every character outside
    [A-Za-z0-9_.-] is replaced, so the result cannot traverse paths.
    """
    base = os.path.basename((value or "").replace("\\", "/"))
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", base)[:max_length]
    if not safe or safe in {".", ".."}:
        raise ValueError("Invalid filename")
    return safe


def process_pdf(
    file_path: str, filename: str, max_pages: int = 15
) -> List[Dict]:
    """Extract at most max_pages pages, keeping user-facing page numbers 1-indexed."""
    if max_pages < 1:
        raise ValueError("max_pages must be positive")

    extracted_pages: List[Dict] = []
    with fitz.open(file_path) as doc:
        if doc.needs_pass:
            raise ValueError("The PDF is password-protected. Remove the password and upload it again.")
        if len(doc) > max_pages:
            raise ValueError(
                f"PDF contains {len(doc)} pages; the configured limit is {max_pages}. "
                "Split the PDF or increase MAX_PDF_PAGES."
            )
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text("text").strip()
            if len(text) < 50 and OCR_ENABLED:
                pix = page.get_pixmap(dpi=150)
                ocr_text = extract_text_from_image(pix.tobytes("png"))
                # A short native text layer is still real text: OCR that fails
                # or finds less must not throw it away.
                if len(ocr_text) > len(text):
                    text = ocr_text
            if text:
                extracted_pages.append(
                    {
                        "text": text,
                        "page": page_num + 1,
                        "document_name": filename,
                    }
                )
    return extracted_pages
