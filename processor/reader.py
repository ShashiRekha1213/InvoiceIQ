"""Stage 1 - read the document: digital text first, OCR for scanned or blurry pages.

Scanned pages are rendered at 300 dpi, cleaned up (grey-scale, contrast, de-noise, sharpen,
Otsu black-and-white) and read with Tesseract. If the result is still unsure, the page is
also tried sideways, because phone photos and fax sheets often arrive rotated. The variant
with the highest mean word confidence wins, and that confidence travels with the result so
the decision can say how trustworthy the text is.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

import numpy as np
import pdfplumber
from PIL import Image, ImageFilter, ImageOps

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OCR_DPI = 300
ROTATE_BELOW = 60.0          # mean word confidence (0-100) below which other orientations are tried


@dataclass
class ReadResult:
    text: str
    mode: str                                   # "text" | "ocr"
    error: str | None = None
    pages: int = 0
    confidence: float | None = None             # mean OCR word confidence, None for digital text
    warnings: list[str] = field(default_factory=list)


def _tesseract_cmd() -> str | None:
    configured = os.getenv("TESSERACT_CMD")
    for candidate in (configured, shutil.which("tesseract"), WINDOWS_TESSERACT):
        if candidate and (os.path.exists(candidate) or shutil.which(candidate)):
            return candidate
    return None


def ocr_available() -> bool:
    return _tesseract_cmd() is not None


def read_pdf(source) -> ReadResult:
    """Read every page; pages without a text layer are OCR'd."""
    chunks: list[str] = []
    confidences: list[float] = []
    warnings: list[str] = []
    used_ocr = False
    ocr_error = None
    with pdfplumber.open(source) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                try:
                    text, confidence = _ocr_page(page)
                    confidences.append(confidence)
                    used_ocr = True
                except Exception as exc:               # tesseract missing / failed
                    ocr_error = (f"Scanned page found but OCR is unavailable ({type(exc).__name__}). "
                                 "Install Tesseract or provide a text-based PDF.")
                    warnings.append(f"Page {number} could not be read ({type(exc).__name__})")
            chunks.append(text)
        pages = len(pdf.pages)

    text = "\n".join(chunks).strip()
    if not text and ocr_error:
        return ReadResult("", "ocr", ocr_error, pages, None, warnings)
    confidence = round(sum(confidences) / len(confidences), 1) if confidences else None
    return ReadResult(text, "ocr" if used_ocr else "text", None, pages, confidence, warnings)


def _ocr_page(page) -> tuple[str, float]:
    import pytesseract

    cmd = _tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    image = page.to_image(resolution=OCR_DPI).original.convert("RGB")
    angle = _skew_angle(ImageOps.grayscale(image))
    if abs(angle) >= 0.5:                               # tilted phone photo: straighten the lines first
        image = image.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")
    text, confidence = _best_ocr(pytesseract, image)
    if confidence < ROTATE_BELOW:                       # sideways phone photo or fax?
        for angle in (90, 270):
            alt_text, alt_confidence = _best_ocr(pytesseract, image.rotate(angle, expand=True, fillcolor="white"))
            if alt_confidence > confidence:
                text, confidence = alt_text, alt_confidence
    return text, confidence


def _best_ocr(pytesseract, image: Image.Image) -> tuple[str, float]:
    """Read the raw and cleaned-up page, each in two layout modes, and keep the most complete plausible reading.

    A reading is plausible if its average confidence is close to the best one; among those, the reading with
    the most confident words wins, so a blurry page keeps its 'Total' line instead of a tidier-looking partial.
    """
    cleaned = preprocess(image)
    readings = []
    for variant in (image, cleaned):
        for psm in (6, 4):
            data = pytesseract.image_to_data(variant, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
            readings.append(_lines_and_confidence(data))            # (text, mean confidence, confident words)
    top_mean = max(mean for _, mean, _ in readings)
    plausible = [r for r in readings if r[1] >= top_mean - 15]     # discard noise-dominated readings
    text, mean, _ = max(plausible, key=lambda r: (r[2], r[1]))
    return text, mean


def _lines_and_confidence(data) -> tuple[str, float, int]:
    lines: dict[tuple, list[str]] = {}
    scores: list[float] = []
    for index, word in enumerate(data["text"]):
        score = float(data["conf"][index])
        if not str(word).strip() or score < 0:
            continue
        key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
        lines.setdefault(key, []).append(str(word))
        scores.append(score)
    text = "\n".join(" ".join(words) for words in lines.values())
    mean = sum(scores) / len(scores) if scores else 0.0
    confident = sum(1 for score in scores if score >= 60)     # words Tesseract is actually confident about
    return text, mean, confident


def _skew_angle(grey: Image.Image) -> float:
    """Find the tilt (within +/-6 degrees) that makes the text rows sharpest: the row profile is most uneven."""
    small = grey.copy()
    small.thumbnail((800, 800))
    ink = small.point(lambda pixel: 255 if pixel < 128 else 0)     # ink on paper, white = text
    best_angle, best_score = 0.0, -1.0
    for step in range(-12, 13):
        angle = step * 0.5
        rows = np.asarray(ink.rotate(angle, resample=Image.BILINEAR, fillcolor=0), dtype=np.float32).sum(axis=1)
        score = float(rows.var())
        if score > best_score:
            best_angle, best_score = angle, score
    return best_angle


def preprocess(image: Image.Image) -> Image.Image:
    """Make a blurry, shadowed or faint scan easier to read: flatten lighting, contrast, de-noise, sharpen, B&W."""
    grey = ImageOps.grayscale(image)
    background = np.asarray(grey.filter(ImageFilter.GaussianBlur(30)), dtype=np.float32) + 1.0
    flat = np.clip(np.asarray(grey, dtype=np.float32) * 255.0 / background, 0, 255).astype(np.uint8)
    grey = ImageOps.autocontrast(Image.fromarray(flat), cutoff=1)
    grey = grey.filter(ImageFilter.MedianFilter(3))
    grey = grey.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=2))
    cut = _otsu_threshold(grey)
    return grey.point(lambda pixel: 255 if pixel > cut else 0)


def _otsu_threshold(grey: Image.Image) -> int:
    """Otsu's method: the grey level that best separates ink from paper."""
    histogram = grey.histogram()
    total = sum(histogram)
    weighted_sum = sum(level * count for level, count in enumerate(histogram))
    background, background_sum, best_score, best_level = 0, 0.0, -1.0, 127
    for level, count in enumerate(histogram):
        background += count
        if background == 0:
            continue
        foreground = total - background
        if foreground == 0:
            break
        background_sum += level * count
        mean_bg = background_sum / background
        mean_fg = (weighted_sum - background_sum) / foreground
        score = background * foreground * (mean_bg - mean_fg) ** 2
        if score > best_score:
            best_score, best_level = score, level
    return best_level
