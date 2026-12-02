"""End-to-end tests: every sample invoice must produce the documented decision (regex engine, no network)."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor import config, extractor, pipeline, rules, storage  # noqa: E402

EXPECTED = {
    "01_happy_path": "APPROVE",
    "02_duplicate_resubmit": "REJECT",
    "03_split_invoice_part1": "APPROVE",
    "04_split_invoice_part2": "APPROVE",
    "05_split_invoice_overbill": "REVIEW",
    "06_missing_fields": "REVIEW",
    "07_unapproved_vendor": "REJECT",
    "08_scanned_image": "REVIEW",
    "09_no_po_reference": "REVIEW",
    "10_math_mismatch": "REVIEW",
    "11_currency_mismatch": "REVIEW",
    "12_closed_po": "REVIEW",
    "13_vendor_name_variant": "APPROVE",
    "14_possible_duplicate": "REVIEW",
    "15_future_dated": "REVIEW",
    "16_discount_line_approve": "APPROVE",
    "17_blurry_scan": "REVIEW",
    "18_multi_invoice_pdf": "REVIEW",
    "19_rotated_scan": "REVIEW",
}


@pytest.fixture(autouse=True)
def regex_only(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture(scope="module")                     # run the whole batch once, not once per test
def batch(tmp_path_factory):
    for key in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):   # module scope cannot use the per-test monkeypatch
        os.environ.pop(key, None)
    conn = storage.connect(tmp_path_factory.mktemp("batch") / "test.db")
    ref = storage.load_reference()
    results = {}
    for pdf in sorted(config.SAMPLES_DIR.glob("*.pdf")):
        results[pdf.stem] = pipeline.process_invoice(pdf, pdf.name, conn, ref)
    return results


@pytest.mark.parametrize("name,expected", EXPECTED.items())
def test_sample_decisions(batch, name, expected):
    outcome = batch[name]
    assert outcome.decision.decision == expected, outcome.decision.reason


def test_every_sample_is_covered():
    assert {p.stem for p in config.SAMPLES_DIR.glob("*.pdf")} == set(EXPECTED)


def test_split_invoices_track_remaining_balance(batch):
    assert batch["04_split_invoice_part2"].decision.summary["po_remaining"] == pytest.approx(6000.00)
    assert batch["05_split_invoice_overbill"].decision.summary["po_remaining"] == pytest.approx(0.00)


def test_implied_po_is_proposed_not_approved(batch):
    d = batch["09_no_po_reference"].decision
    assert d.decision == "REVIEW" and d.summary["proposed_po"] == "PO-5004"


def test_due_date_uses_vendor_terms(batch):
    assert batch["01_happy_path"].decision.summary["due_date"]


def test_regex_extraction_is_clean():
    text = "Acme Supplies Ltd\nINVOICE\nInvoice No: INV 1001\nDate: 2026-11-02\nPO Reference: PO 5001\n" \
           "Widgets  800.00\nSubtotal: 800.00\nTax: 80.00\nTotal Due: 880.00"
    f = extractor.clean_fields(extractor.extract_regex(text))
    assert (f["vendor"], f["invoice_no"], f["po"], f["total"]) == ("Acme Supplies Ltd", "INV 1001", "PO-5001", 880.0)
    assert f["line_items"] == [{"description": "Widgets", "amount": 800.0}]


def test_vendor_resolution():
    vendors = storage.load_reference().vendors
    assert rules.resolve_vendor("ACME SUPPLIES LIMITED", vendors)[1] == "normalised"
    assert rules.resolve_vendor("Acme Suplies Ltd", vendors)[1] == "fuzzy"
    assert rules.resolve_vendor("Totally Unknown LLC", vendors)[1] == "none"
