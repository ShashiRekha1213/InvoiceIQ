"""Tests for the hardened pipeline: strict parsing, OCR handling, LLM cross-checks, reasoning and automatic approval.

LLM engines are replaced with fakes, so these run offline and never spend API quota.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor import config, extractor, pipeline, reader, reasoner, rules, storage  # noqa: E402
from processor.rules import APPROVE, REVIEW  # noqa: E402

SAMPLE_01 = """Acme Supplies Ltd
INVOICE
Invoice No: INV-1001
Date: 2026-11-02
PO Reference: PO-5001
Currency: USD
Widgets x100 800.00
Shipping 150.00
Subtotal: 950.00
Tax: 100.00
Total Due: 1,050.00"""


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


# --------------------------------------------------------------------------- parsing
def test_money_parsing_is_strict_and_handles_credits_and_european_formats():
    assert extractor.to_number("1,050.00") == 1050.0
    assert extractor.to_number("(150.00)") == -150.0
    assert extractor.to_number("-$150.00") == -150.0
    assert extractor.to_number("1.050,00") == 1050.0
    assert extractor.to_number("1,O5O.OO") is None       # OCR noise is never silently converted to a number
    assert extractor.to_number("") is None


def test_ocr_key_treats_common_ocr_confusions_as_equal_but_norm_key_does_not():
    assert extractor.ocr_key("INV-1OO1") == extractor.ocr_key("INV-1001")
    assert extractor.norm_key("INV-1OO1") != extractor.norm_key("INV-1001")


def test_discount_lines_are_parsed_as_negative_amounts():
    text = "Training workshop  1,650.00\nEarly payment discount  -150.00\nSubtotal: 1,500.00\nTotal Due: 1,500.00"
    items = extractor.extract_regex(text)["line_items"]
    assert [i["amount"] for i in items] == [1650.0, -150.0]


def test_vendor_is_found_on_a_line_that_contains_a_known_vendor():
    text = "Scan 0007  |  Page 1\nACME SUPPLIES LTD  12 Harbour Road\nINVOICE\nTotal Due: 10.00"
    assert extractor.extract_regex(text, ["Acme Supplies Ltd"])["vendor"] == "ACME SUPPLIES LTD"


def test_several_invoice_numbers_in_one_document_are_flagged_once():
    two = "Invoice No: UM-320\nTotal Due: 990.00\n\nInvoice No: UM-321\nTotal Due: 1,210.00"
    assert len(extractor.multi_invoice_warnings(two)) == 1
    same = "Invoice No: UM-320\nPlease quote invoice no: UM-320"
    assert extractor.multi_invoice_warnings(same) == []
    ocr_noise = "Invoice No: UM-32O\nInvoice No: UM-320"   # the same number read twice, once with an OCR error
    assert extractor.multi_invoice_warnings(ocr_noise) == []


# --------------------------------------------------------------------------- grounding
def test_total_that_only_matches_after_ocr_correction_is_flagged_not_accepted():
    fields = {"total": 1050.0, "invoice_no": None}
    problems = extractor.verify_against_text(fields, "Total Due: 1,O5O.OO")
    assert any("only after OCR character correction" in p for p in problems)
    assert extractor.verify_against_text(fields, "Total Due: 1,050.00") == []


def test_invented_total_is_flagged_as_not_found():
    problems = extractor.verify_against_text({"total": 9999.0, "invoice_no": None}, SAMPLE_01)
    assert any("not found" in p for p in problems)


def test_llm_and_rule_parser_must_agree_on_the_total():
    warnings = extractor.cross_check({"total": 9999.0}, {"total": 1050.0})
    assert warnings and "disagree on the total" in warnings[0]


def test_llm_value_that_disagrees_with_the_document_routes_to_review(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    wrong = {"vendor": "Acme Supplies Ltd", "invoice_no": "INV-1001", "date": "2026-11-02", "po": "PO-5001",
             "currency": "USD", "subtotal": 950, "tax": 100, "total": 9999.0, "line_items": [],
             "evidence": {"total": "9,999.00"}, "uncertain": []}
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: wrong)
    result = extractor.extract(SAMPLE_01, ["Acme Supplies Ltd"])
    assert any("disagree on the total" in w for w in result.warnings)
    assert result.method == "Gemini LLM"


def test_llm_uncertainty_becomes_a_warning(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    unsure = {"vendor": "Acme Supplies Ltd", "invoice_no": "INV-1001", "date": "2026-11-02", "po": "PO-5001",
              "currency": "USD", "total": 1050.0, "uncertain": ["tax", "not_a_field"]}
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: unsure)
    warnings = extractor.extract(SAMPLE_01).warnings
    assert "The model is unsure about the tax" in warnings
    assert not any("not_a_field" in w for w in warnings)


def test_key_field_the_llm_missed_is_filled_from_the_rule_parser_with_a_warning(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    missing_total = {"vendor": "Acme Supplies Ltd", "invoice_no": "INV-1001", "date": "2026-11-02",
                     "po": "PO-5001", "currency": "USD", "total": None, "line_items": []}
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: missing_total)
    result = extractor.extract(SAMPLE_01)
    assert result.fields["total"] == 1050.0
    assert any("total was read by the rule parser only" in w for w in result.warnings)


# --------------------------------------------------------------------------- reasoning
def _review_decision():
    d = rules.Decision(decision=REVIEW)
    d.add("Arithmetic", "fail", "subtotal 950.00 + tax 100.00 = 1,050.00, but total is 1,200.00",
          REVIEW, "Invoice arithmetic does not add up")
    d.ask("Ask the vendor to confirm the correct subtotal, tax and total.")
    return d


def test_grounding_accepts_numbers_from_the_record_and_rejects_invented_ones():
    facts = {"total": 1050.0, "invoice_date": "2026-11-02"}
    assert reasoner.grounded("Total 1,050.00 dated 2026-11-02 does not match.", facts)
    assert not reasoner.grounded("The gap of 150.00 is a discount.", facts)


def test_approval_is_automatic_and_never_sent_to_a_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: calls.append(prompt) or "should not be used")
    d = rules.Decision(decision=APPROVE)
    reasoner.explain(d, {"total": 1050.0})
    assert calls == []
    assert d.reasoning is None
    assert d.reasoning_engine.startswith("Automatic approval")


def test_review_reasoning_comes_from_the_llm_when_grounded(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "The total 1,200.00 does not add up to 1,050.00. "
                                                              "Ask the vendor to confirm the total.")
    d = _review_decision()
    reasoner.explain(d, {"total": 1200.0})
    assert d.reasoning_engine == "Gemini LLM"
    assert d.reason == d.reasoning
    assert "1,050.00" in d.reasoning


def test_ungrounded_llm_reply_is_discarded_and_rules_are_shown(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "A refund of 4,321.00 is owed.")
    d = _review_decision()
    reasoner.explain(d, {"total": 1200.0})
    assert d.reasoning is None
    assert "quoted figures not in the record" in d.reasoning_engine
    assert d.reason == "Invoice arithmetic does not add up"


def test_gemini_failure_falls_back_to_rules(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    def broken(prompt):
        raise ConnectionError("no route")
    monkeypatch.setattr(reasoner, "_gemini", broken)
    d = _review_decision()
    reasoner.explain(d, {"total": 1200.0})
    assert d.reasoning is None


def test_without_keys_the_rule_reasons_are_the_explanation():
    d = _review_decision()
    reasoner.explain(d, {"total": 1200.0})
    assert d.reasoning is None
    assert d.reasoning_engine == "Rules only (no LLM key configured)"
    assert d.reason == "Invoice arithmetic does not add up"


# --------------------------------------------------------------------------- pipeline behaviour
def test_auto_approval_is_flagged_and_review_is_not(tmp_path):
    conn = storage.connect(tmp_path / "t.db")
    ref = storage.load_reference()
    approved = pipeline.process_invoice(config.SAMPLES_DIR / "01_happy_path.pdf", "01", conn, ref).decision
    review = pipeline.process_invoice(config.SAMPLES_DIR / "06_missing_fields.pdf", "06", conn, ref).decision
    assert approved.decision == APPROVE and approved.summary["auto_approved"] is True
    assert approved.summary["approval"].startswith("Automatic")
    assert review.summary["auto_approved"] is False
    assert review.reasoning_engine == "Rules only (no LLM key configured)"


def test_discount_invoice_is_approved_automatically(tmp_path):
    conn = storage.connect(tmp_path / "t.db")
    outcome = pipeline.process_invoice(config.SAMPLES_DIR / "16_discount_line_approve.pdf", "16", conn, storage.load_reference())
    assert outcome.decision.decision == APPROVE
    assert outcome.extraction.fields["line_items"][1]["amount"] == -150.0


def test_rotated_scan_is_straightened_before_reading(tmp_path):
    result = reader.read_pdf(config.SAMPLES_DIR / "19_rotated_scan.pdf")
    assert result.mode == "ocr"
    assert "HC-902" in result.text
    assert result.confidence is not None and result.confidence > 60


def test_ocr_auto_approve_is_off_by_default_and_opt_in(tmp_path, monkeypatch):
    ref = storage.load_reference()
    assert config.OCR_AUTO_APPROVE_MIN_CONFIDENCE is None
    default = pipeline.process_invoice(config.SAMPLES_DIR / "08_scanned_image.pdf", "08",
                                       storage.connect(tmp_path / "a.db"), ref).decision
    assert default.decision == REVIEW

    monkeypatch.setattr(config, "OCR_AUTO_APPROVE_MIN_CONFIDENCE", 50.0)
    opted_in = pipeline.process_invoice(config.SAMPLES_DIR / "08_scanned_image.pdf", "08",
                                        storage.connect(tmp_path / "b.db"), ref).decision
    assert opted_in.decision == APPROVE
    assert opted_in.summary["ocr_auto_accepted"] is True


def test_messy_scans_are_never_auto_approved_by_default(tmp_path):
    conn = storage.connect(tmp_path / "m.db")
    ref = storage.load_reference()
    for scan in sorted((config.SAMPLES_DIR / "messy").glob("*.pdf")):
        outcome = pipeline.process_invoice(scan, scan.name, conn, ref)
        assert outcome.decision.decision == REVIEW, scan.name
        conn.execute("DELETE FROM runs")
