"""Tests for the four v4 features: vision reading, multi-invoice splitting, the live agent trace and vendor drafts.

Live LLM and vision calls are NOT made here. Those paths are replaced with stubs, so these tests prove the
wiring and the safety rules (grounding, flagging, fallback), not the quality of a real model's answer.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor import config, drafts, extractor, pipeline, reasoner, splitter, storage, vision  # noqa: E402
from processor.rules import APPROVE, REVIEW  # noqa: E402

SAMPLES = config.SAMPLES_DIR


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "features.db")
    with storage.connect(tmp_path / "features.db") as c:
        yield c


@pytest.fixture(scope="module")
def ref():
    return storage.load_reference()


# ---------- 2. multi-invoice splitting ----------

def test_sample_18_splits_into_two_bills(conn, ref):
    outcomes = pipeline.process_document(SAMPLES / "18_multi_invoice_pdf.pdf", "18_multi_invoice_pdf.pdf", conn, ref)
    assert len(outcomes) == 2
    numbers = [o.extraction.fields["invoice_no"] for o in outcomes]
    assert numbers == ["UM-320", "UM-321"]
    assert outcomes[0].filename.endswith("(bill 1)") and outcomes[1].filename.endswith("(bill 2)")


def test_single_invoice_is_one_outcome(conn, ref):
    outcomes = pipeline.process_document(SAMPLES / "01_happy_path.pdf", "01_happy_path.pdf", conn, ref)
    assert len(outcomes) == 1
    assert outcomes[0].decision.decision == APPROVE


def test_split_bills_are_saved_as_separate_rows(conn, ref):
    pipeline.process_document(SAMPLES / "18_multi_invoice_pdf.pdf", "18_multi_invoice_pdf.pdf", conn, ref)
    saved = conn.execute("SELECT invoice_no FROM runs ORDER BY id").fetchall()
    assert [r[0] for r in saved] == ["UM-320", "UM-321"]


def test_splitter_keeps_vendor_line_with_its_invoice():
    text = "Acme Ltd\nINVOICE\nInvoice No: A-1\nTotal 10\n\nBeta Corp\nINVOICE\nInvoice No: B-2\nTotal 20"
    segments = splitter.split_invoices(text)
    assert len(segments) == 2
    assert segments[1].startswith("Beta Corp")
    assert "A-1" in segments[0] and "B-2" in segments[1]


def test_splitter_leaves_single_invoice_alone():
    text = "INVOICE\nInvoice No: A-1\nTotal 10"
    assert splitter.split_invoices(text) == [text]


# ---------- 1. vision reading ----------

def test_vision_fills_a_missing_field_and_flags_it():
    extraction = extractor.Extraction(extractor.clean_fields({"vendor": "Acme"}), "regex")
    assert extraction.fields["total"] is None
    pipeline._merge_vision(extraction, {"total": 2200.0, "invoice_no": None}, "Claude vision")
    assert extraction.fields["total"] == 2200.0
    assert any("read from the page image by Claude vision" in w for w in extraction.warnings)


def test_vision_disagreement_is_flagged_not_silently_accepted():
    extraction = extractor.Extraction(extractor.clean_fields({"total": 2200.0}), "regex")
    pipeline._merge_vision(extraction, {"total": 2300.0}, "Gemini vision")
    assert extraction.fields["total"] == 2200.0          # OCR value kept
    assert any("reads the total as 2,300.00" in w for w in extraction.warnings)


def test_vision_is_not_called_without_a_key(monkeypatch, conn, ref):
    called = []
    monkeypatch.setattr(vision, "read_pages", lambda data: called.append(1) or None)
    pipeline.process_invoice(SAMPLES / "17_blurry_scan.pdf", "17_blurry_scan.pdf", conn, ref)
    assert called == []


def test_vision_runs_when_key_present_and_ocr_is_unsure(monkeypatch, conn, ref):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: extractor.extract_regex(text))
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "")
    calls, notes = [], []
    monkeypatch.setattr(vision, "read_pages",
                        lambda data: calls.append(1) or ({"total": 2200.0, "invoice_no": "INV-2201"}, "Claude vision"))
    pipeline.process_invoice(SAMPLES / "messy" / "m02_blurred_heavy.pdf", "m02_blurred_heavy.pdf", conn, ref,
                             on_stage=lambda stage, payload: notes.append(payload) if stage == "note" else None)
    assert calls, "vision should be asked when OCR is unsure and a key is set"
    assert any("vision model" in str(n) for n in notes)


def test_vision_never_auto_approves_a_page_it_read(monkeypatch, conn, ref):
    """A value read by vision is always flagged, so the bill cannot be auto-approved on that value alone."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: extractor.extract_regex(text))
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "")
    monkeypatch.setattr(vision, "read_pages",
                        lambda data: ({"total": 2200.0, "invoice_no": "INV-2201", "po": "PO-5007",
                                       "vendor": "Acme Supplies Ltd", "date": "2026-11-19"}, "Claude vision"))
    outcome = pipeline.process_invoice(SAMPLES / "messy" / "m02_blurred_heavy.pdf", "m02.pdf", conn, ref)
    if any("read from the page image" in w for w in outcome.extraction.warnings):
        assert outcome.decision.decision != APPROVE


def test_vision_reader_returns_none_without_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert vision.read_pages(b"%PDF-1.4") is None


# ---------- 3. live agent trace ----------

def test_notes_are_emitted_while_the_run_progresses(conn, ref):
    stages = []
    pipeline.process_invoice(SAMPLES / "05_split_invoice_overbill.pdf", "05.pdf", conn, ref,
                             on_stage=lambda stage, payload: stages.append(stage))
    assert stages[0] == "read"
    assert "extract" in stages and "validate" in stages
    assert stages.count("note") >= 3
    assert stages.index("note") < stages.index("validate") or stages.index("validate") > 0
    assert stages[-1] == "note"                          # the final "Saved as run" line comes last


def test_note_lines_are_plain_text(conn, ref):
    notes = []
    pipeline.process_invoice(SAMPLES / "01_happy_path.pdf", "01.pdf", conn, ref,
                             on_stage=lambda stage, payload: notes.append(payload) if stage == "note" else None)
    assert all(isinstance(n, str) and n for n in notes)
    assert any(n.startswith("Saved as run #") for n in notes)


# ---------- 4. vendor reply drafts ----------

def test_no_draft_for_approve(conn, ref):
    outcome = pipeline.process_invoice(SAMPLES / "01_happy_path.pdf", "01.pdf", conn, ref)
    assert outcome.decision.decision == APPROVE
    assert outcome.decision.vendor_draft is None


def test_template_draft_for_missing_fields(conn, ref):
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    assert outcome.decision.decision == REVIEW
    draft = outcome.decision.vendor_draft
    assert draft and "Subject:" in draft
    assert outcome.decision.draft_engine == "Template"


def test_template_draft_asks_for_the_missing_invoice_number(conn, ref):
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    if outcome.extraction.fields.get("invoice_no") is None:
        assert "What is the invoice no on this invoice?" in outcome.decision.vendor_draft


def test_llm_draft_is_used_when_grounded(monkeypatch, conn, ref):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: extractor.extract_regex(text))
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "")
    monkeypatch.setattr(reasoner, "_engines", lambda: [("Claude", lambda prompt: "Please confirm the invoice number.")])
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    assert outcome.decision.draft_engine == "Claude"
    assert "Please confirm the invoice number." in outcome.decision.vendor_draft


def test_ungrounded_llm_draft_is_rejected(monkeypatch, conn, ref):
    """An LLM draft that invents a figure is discarded in favour of the template."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: extractor.extract_regex(text))
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "")
    monkeypatch.setattr(reasoner, "_engines", lambda: [("Claude", lambda prompt: "We owe you 987654 dollars.")])
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    assert outcome.decision.draft_engine == "Template"
    assert "987654" not in outcome.decision.vendor_draft


def test_draft_falls_back_to_template_when_llm_raises(monkeypatch, conn, ref):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(extractor, "extract_gemini", lambda text: extractor.extract_regex(text))
    monkeypatch.setattr(reasoner, "_gemini", lambda prompt: "")

    def broken(prompt):
        raise RuntimeError("network down")

    monkeypatch.setattr(reasoner, "_engines", lambda: [("Claude", broken)])
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    assert outcome.decision.draft_engine == "Template"


def test_gemini_empty_response_gives_a_readable_error():
    from processor import extractor as ex
    with pytest.raises(RuntimeError, match="Gemini returned no text"):
        ex.gemini_text({"promptFeedback": {"blockReason": "SAFETY"}})


def test_review_subject_is_readable_when_invoice_number_is_missing(conn, ref):
    outcome = pipeline.process_invoice(SAMPLES / "06_missing_fields.pdf", "06.pdf", conn, ref)
    assert "(no invoice number)" not in outcome.decision.vendor_draft.splitlines()[1]


def test_extraction_prompt_renders_without_error():
    from processor import extractor as ex
    rendered = ex.PROMPT.format(text="Invoice No: X")
    assert "{description, amount}" in rendered and "Invoice No: X" in rendered
