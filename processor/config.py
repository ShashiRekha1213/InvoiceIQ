"""Central configuration: paths, thresholds and API keys (loaded from .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = BASE_DIR / "samples"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = Path(os.getenv("INVOICE_DB", BASE_DIR / "invoices.db"))

# Business rules (override in .env if needed)
TOLERANCE = float(os.getenv("AMOUNT_TOLERANCE", "0.02"))          # +/-2% on the PO balance
MAX_INVOICE_AGE_DAYS = int(os.getenv("MAX_INVOICE_AGE_DAYS", "180"))
FUTURE_DATE_GRACE_DAYS = 1
POSSIBLE_DUPLICATE_WINDOW_DAYS = 7
VENDOR_FUZZY_THRESHOLD = 0.88
MATH_TOLERANCE = 0.02
TAX_RATE_TOLERANCE_PCT = 0.1                                       # printed rate vs tax / subtotal, in points                                              # absolute, for subtotal + tax = total

# OCR policy. By default every OCR-read invoice goes to a person, because a misread digit can
# move money. Set OCR_AUTO_APPROVE_MIN_CONFIDENCE (0-100) in .env to let very clean scans
# auto-approve when every other rule passes. Leave it empty to keep the conservative default.
OCR_TOO_BLURRY_BELOW = 50.0
# Below this mean OCR word confidence a bill is 'noisy': the vision model also reads the page, and both readings are merged.
VISION_BELOW_CONFIDENCE = float(os.getenv("VISION_BELOW_CONFIDENCE", "80"))                                        # mean word confidence below this = unreadable
OCR_AUTO_APPROVE_MIN_CONFIDENCE = (float(os.getenv("OCR_AUTO_APPROVE_MIN_CONFIDENCE", "") or 0) or None)

# How long stored decisions are kept. Records not touched for this many days are purged on startup.
RUN_RETENTION_DAYS = int(os.getenv("RUN_RETENTION_DAYS", "30"))

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def anthropic_key() -> str:
    return os.getenv("ANTHROPIC_API_KEY", "").strip()


def gemini_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def engine_name() -> str:
    """Which extraction engine will be tried first."""
    if gemini_key():
        return "Gemini LLM"
    return "Regex rules"
