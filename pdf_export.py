"""Write a queue of reviewed scans to a multi-page PDF."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image as PillowImage

from scanner import Image, ScanError

PDF_DPI = 150
A4_PIXELS = (round(210 * PDF_DPI / 25.4), round(297 * PDF_DPI / 25.4))
MARGIN_PIXELS = round(8 * PDF_DPI / 25.4)


@dataclass(frozen=True)
class PdfPage:
    source: Path
    title: str
    png: bytes

    def preview(self) -> Image:
        return cv2.imdecode(np.frombuffer(self.png, np.uint8), cv2.IMREAD_UNCHANGED)


def queue_page(source: Path, title: str, scan: Image) -> PdfPage:
    ok, encoded = cv2.imencode(".png", scan)
    if not ok:
        raise ScanError("Could not add the scan to the PDF queue.")
    return PdfPage(source, title, encoded.tobytes())


def prepare_page(page: PdfPage) -> PillowImage.Image:
    with PillowImage.open(BytesIO(page.png)) as scan:
        page_size = A4_PIXELS[::-1] if scan.width > scan.height else A4_PIXELS
        available_width = page_size[0] - 2 * MARGIN_PIXELS
        available_height = page_size[1] - 2 * MARGIN_PIXELS
        scale = min(available_width / scan.width, available_height / scan.height)
        size = max(1, round(scan.width * scale)), max(1, round(scan.height * scale))
        content = scan.convert("RGB").resize(size, PillowImage.Resampling.LANCZOS)
        canvas = PillowImage.new("RGB", page_size, "white")
        canvas.paste(content, ((canvas.width - content.width) // 2, (canvas.height - content.height) // 2))
        return canvas


def export_pdf(path: Path, pages: Sequence[PdfPage]) -> None:
    if path.suffix.lower() != ".pdf":
        raise ScanError("Choose a filename ending in .pdf.")
    if not pages:
        raise ScanError("Add at least one scan before exporting a PDF.")
    if path.exists() and any(page.source.exists() and path.samefile(page.source) for page in pages):
        raise ScanError("Choose a different PDF filename so the source file is preserved.")

    rendered = [prepare_page(page) for page in pages]
    try:
        with TemporaryDirectory(prefix="scanner-pdf-", dir=path.parent) as folder:
            draft = Path(folder) / "scan.pdf"
            rendered[0].save(
                draft, "PDF", save_all=True, append_images=rendered[1:], resolution=PDF_DPI, title=path.stem, quality=92,
            )
            draft.replace(path)
    finally:
        for page in rendered:
            page.close()
