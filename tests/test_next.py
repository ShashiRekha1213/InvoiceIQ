"""Edge cases (credit notes, tax-rate, cross-vendor duplicates, FX), the review queue and reviewer learning.

Each test writes a small PDF, runs it through the real pipeline and checks the decision and the reason.
"""
import sys
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor import config, pipeline, storage  # noqa: E402
from processor.rules import APPROVE, REJECT, REVIEW  # noqa: E402


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture
def conn(tmp_path):
    with storage.connect(tmp_path / "next.db") as c:
        yield c


@pytest.fixture(scope="module")
def ref():
    return storage.load_reference()


def write_pdf(path, lines):
    pdf = canvas.Canvas(str(path), pagesize=letter)
    y = 740
    for line in lines:
        pdf.drawString(60, y, line)
        y -= 22
    pdf.save()
    return path


def invoice_pdf(tmp_path, name, vendor, number, po, total, extra=(), date="2026-11-20"):
    lines = ["INVOICE", vendor, f"Invoice No: {number}", f"Date: {date}", f"PO Reference: {po}", *extra,
             f"Total {total:.2f}"]
    return write_pdf(tmp_path / name, lines)


def run_file(conn, ref, path):
    return pipeline.process_invoice(path, path.name, conn, ref)


def invoice_number_of(conn, filename):
    return conn.execute("SELECT invoice_no FROM runs WHERE filename=?", (filename,)).fetchone()[0]


def check_detail(outcome, name):
    return next((c["detail"] for c in outcome.decision.checks if c["check"] == name), None)


# ---------- credit notes ----------

def test_credit_note_against_an_approved_invoice_is_held_for_a_person(tmp_path, conn, ref):
    first = run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    assert first.decision.decision == APPROVE
    number = invoice_number_of(conn, "01_happy_path.pdf")
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-1", "PO-5001", 100.0,
                         extra=(f"Against invoice {number}", "CREDIT NOTE"))
    outcome = run_file(conn, ref, credit)
    assert outcome.decision.decision == REVIEW
    assert "needs a person to confirm" in outcome.decision.reason
    assert "reverses approved invoice" in check_detail(outcome, "Credit note")
    assert "PO balance will be reduced" in check_detail(outcome, "Credit note")


def test_approving_a_credit_note_reduces_the_po_balance(tmp_path, conn, ref):
    run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    number = invoice_number_of(conn, "01_happy_path.pdf")
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-1", "PO-5001", 100.0,
                         extra=(f"Against invoice {number}", "CREDIT NOTE"))
    outcome = run_file(conn, ref, credit)
    assert storage.billed_for_po(conn, "PO-5001") == pytest.approx(1050.0)
    storage.record_action(conn, outcome.run_id, "approve", "Asha", "Confirmed with vendor", employee_code="EMP-101")
    assert storage.billed_for_po(conn, "PO-5001") == pytest.approx(950.0)   # credit subtracts, not adds


def test_credit_note_naming_no_known_invoice_is_held(tmp_path, conn, ref):
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-9", "PO-5001", 50.0,
                         extra=("Against invoice INV-9999", "CREDIT NOTE"))
    outcome = run_file(conn, ref, credit)
    assert outcome.decision.decision == REVIEW
    assert "unknown invoice INV-9999" in outcome.decision.reason


def test_credit_larger_than_the_invoice_it_reverses_is_held(tmp_path, conn, ref):
    run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    number = invoice_number_of(conn, "01_happy_path.pdf")
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-2", "PO-5001", 1200.0,
                         extra=(f"Against invoice {number}", "CREDIT NOTE"))
    outcome = run_file(conn, ref, credit)
    assert outcome.decision.decision == REVIEW
    assert "larger than the invoice" in outcome.decision.reason or "exceeds" in outcome.decision.reason


def test_credit_without_a_reference_is_held(tmp_path, conn, ref):
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-3", "PO-5001", 40.0, extra=("CREDIT NOTE",))
    outcome = run_file(conn, ref, credit)
    assert outcome.decision.decision == REVIEW
    assert "does not name the invoice" in outcome.decision.reason


# ---------- tax rate ----------

def test_tax_that_does_not_match_the_printed_rate_is_held(tmp_path, conn, ref):
    pdf = write_pdf(tmp_path / "tax.pdf", ["INVOICE", "Acme Supplies Ltd", "Invoice No: TX-1", "Date: 2026-11-20",
                                           "PO Reference: PO-5007", "Subtotal 100.00", "VAT (20%) 25.00",
                                           "Total 125.00"])
    outcome = run_file(conn, ref, pdf)
    assert outcome.decision.decision == REVIEW
    assert "does not match the printed rate" in outcome.decision.reason


def test_tax_matching_the_printed_rate_passes(tmp_path, conn, ref):
    pdf = write_pdf(tmp_path / "tax_ok.pdf", ["INVOICE", "Acme Supplies Ltd", "Invoice No: TX-2", "Date: 2026-11-20",
                                              "PO Reference: PO-5007", "Subtotal 100.00", "VAT (20%) 20.00",
                                              "Total 120.00"])
    outcome = run_file(conn, ref, pdf)
    assert outcome.decision.decision == APPROVE
    assert "matching the printed 20%" in check_detail(outcome, "Tax rate")


# ---------- cross-vendor duplicates ----------

def test_same_invoice_under_another_vendor_name_is_held(tmp_path, conn, ref):
    run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    number = invoice_number_of(conn, "01_happy_path.pdf")
    impostor = invoice_pdf(tmp_path, "impostor.pdf", "Globex Logistics", number, "PO-5002", 1050.0)
    outcome = run_file(conn, ref, impostor)
    assert outcome.decision.decision == REVIEW
    assert "under a different vendor name" in outcome.decision.reason


# ---------- currency with indicative conversion ----------

def test_foreign_currency_bill_shows_its_converted_value(tmp_path, conn, ref):
    pdf = invoice_pdf(tmp_path, "eur.pdf", "Acme Supplies Ltd", "EUR-1", "PO-5001", 1000.0,
                      extra=("Currency: EUR",))
    outcome = run_file(conn, ref, pdf)
    assert outcome.decision.decision == REVIEW
    detail = check_detail(outcome, "Currency")
    assert "1,087.00 USD" in detail and "does not fit" in detail


# ---------- review queue ----------

def test_queue_lists_held_bills_and_settles_them(conn, ref):
    outcome = run_file(conn, ref, config.SAMPLES_DIR / "10_math_mismatch.pdf")
    assert outcome.decision.decision == REVIEW
    queue = storage.open_queue(conn)
    assert outcome.run_id in set(queue.id)

    storage.record_action(conn, outcome.run_id, "claim", "Asha", "Reviewed evidence", employee_code="EMP-101")
    storage.record_action(conn, outcome.run_id, "comment", "Asha", "Checking the PDF", employee_code="EMP-101")
    assert storage.open_queue(conn).id.tolist().count(outcome.run_id) == 1     # claiming does not settle it

    storage.record_action(conn, outcome.run_id, "approve", "Asha", "Vendor confirmed the total", employee_code="EMP-101")
    assert conn.execute("SELECT decision FROM runs WHERE id=?", (outcome.run_id,)).fetchone()[0] == APPROVE
    assert outcome.run_id not in set(storage.open_queue(conn).id)
    trail = storage.history_for_run(conn, outcome.run_id)
    assert trail.action.tolist() == ["claim", "comment", "approve"]
    assert set(trail.actor) == {"Asha"}
    assert set(trail.employee_code) == {"EMP-101"}


def test_reviewer_actions_survive_a_restart(tmp_path, ref):
    db = tmp_path / "restart.db"
    with storage.connect(db) as conn:
        outcome = run_file(conn, ref, config.SAMPLES_DIR / "10_math_mismatch.pdf")
        storage.record_action(conn, outcome.run_id, "reject", "Ravi", "Duplicate of an earlier bill", employee_code="EMP-101")
    with storage.connect(db) as conn:
        assert conn.execute("SELECT decision FROM runs WHERE id=?", (outcome.run_id,)).fetchone()[0] == REJECT
        assert storage.history_for_run(conn, outcome.run_id).actor.tolist() == ["Ravi"]


def test_a_decided_bill_cannot_be_decided_again(conn, ref):
    outcome = run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    with pytest.raises(ValueError, match="only held bills"):
        storage.record_action(conn, outcome.run_id, "approve", "Asha", "Reviewed evidence", employee_code="EMP-101")


def test_action_needs_a_signed_in_reviewer(conn, ref):
    outcome = run_file(conn, ref, config.SAMPLES_DIR / "10_math_mismatch.pdf")
    with pytest.raises(ValueError, match="reviewer name"):
        storage.record_action(conn, outcome.run_id, "claim", "  ")


def test_unregistered_name_cannot_act(conn, ref):
    outcome = run_file(conn, ref, config.SAMPLES_DIR / "10_math_mismatch.pdf")
    with pytest.raises(ValueError, match="employee code"):
        storage.record_action(conn, outcome.run_id, "approve", "mallory")
    assert conn.execute("SELECT decision FROM runs WHERE id=?", (outcome.run_id,)).fetchone()[0] == REVIEW


# ---------- learning from reviewers ----------

def test_repeated_approvals_for_a_vendor_suggest_a_rule_but_change_nothing(tmp_path, conn, ref):
    run_ids, categories = [], []
    for n, amount in enumerate((333.0, 444.0, 555.0)):          # different amounts: not a duplicate of each other
        path = write_pdf(tmp_path / f"nopo{n}.pdf", ["INVOICE", "Acme Supplies Ltd", f"Invoice No: NP-{n}",
                                                     "Date: 2026-11-20", f"Total {amount:.2f}"])
        outcome = run_file(conn, ref, path)
        assert outcome.decision.decision == REVIEW
        run_ids.append(outcome.run_id)
        categories.append(storage.failing_category(
            conn.execute("SELECT details FROM runs WHERE id=?", (outcome.run_id,)).fetchone()[0]))
    assert len(set(categories)) == 1
    category = categories[0]

    before = storage.similar_cases(conn, "Acme Supplies Ltd", category)
    assert before["approved"] == 0 and storage.pattern_suggestion(before) is None

    for run_id in run_ids[:2]:
        storage.record_action(conn, run_id, "approve", "Asha", "Same PO as last month", employee_code="EMP-101")
    two = storage.similar_cases(conn, "Acme Supplies Ltd", category)
    assert two["approved"] == 2 and storage.pattern_suggestion(two) is None       # two is not a pattern

    storage.record_action(conn, run_ids[2], "approve", "Asha", "Same PO as last month", employee_code="EMP-101")
    three = storage.similar_cases(conn, "Acme Supplies Ltd", category)
    assert three["approved"] == 3
    hint = storage.pattern_suggestion(three)
    assert hint and "Consider a standing rule" in hint and "a person must still decide" in hint
    assert conn.execute("SELECT decision FROM runs WHERE id=?", (run_ids[0],)).fetchone()[0] == APPROVE


def test_credit_note_number_is_read_from_its_own_label(tmp_path, conn, ref):
    run_file(conn, ref, config.SAMPLES_DIR / "01_happy_path.pdf")
    number = invoice_number_of(conn, "01_happy_path.pdf")
    credit = invoice_pdf(tmp_path, "credit.pdf", "Acme Supplies Ltd", "CN-7", "PO-5001", 100.0,
                         extra=(f"Against invoice {number}", "CREDIT NOTE"))
    outcome = run_file(conn, ref, credit)
    assert outcome.extraction.fields["invoice_no"] == "CN-7"
    assert "Missing" not in outcome.decision.reason


# ---------- extraction regressions ----------

def test_whole_number_total_is_read(tmp_path, conn, ref):
    pdf = write_pdf(tmp_path / "whole.pdf", ["INVOICE", "Acme Supplies Ltd", "Invoice No: W-1", "Date: 2026-11-20",
                                             "PO Reference: PO-5007", "Total 118"])
    outcome = run_file(conn, ref, pdf)
    assert outcome.extraction.fields["total"] == 118.0


def test_tax_registration_number_is_not_taken_as_tax(tmp_path, conn, ref):
    pdf = write_pdf(tmp_path / "taxid.pdf", ["INVOICE", "Acme Supplies Ltd", "Invoice No: T-9", "Date: 2026-11-20",
                                             "PO Reference: PO-5007", "Subtotal 100.00", "Tax ID 12345",
                                             "Total 100.00"])
    outcome = run_file(conn, ref, pdf)
    assert outcome.extraction.fields["tax"] is None
    assert outcome.decision.decision == APPROVE


def test_approving_held_bills_cannot_push_a_po_past_its_amount(tmp_path, conn, ref):
    """PO-5005 is worth 4,200. Three held bills of 4,200 each: only the first may be approved."""
    ids = []
    for number in ("HC-1", "HC-2", "HC-3"):
        pdf = invoice_pdf(tmp_path, f"{number}.pdf", "Hooli Cloud Inc", number, "PO-5005", 4200.0,
                          date="2030-01-01")                  # future-dated, so each bill is held for a person
        outcome = run_file(conn, ref, pdf)
        assert outcome.decision.decision == REVIEW
        ids.append(outcome.run_id)
    storage.record_action(conn, ids[0], "approve", "Asha", "Reviewed evidence", employee_code="EMP-101")
    with pytest.raises(ValueError, match="would take PO-5005"):
        storage.record_action(conn, ids[1], "approve", "Asha", "Reviewed evidence", employee_code="EMP-101")
    assert conn.execute("SELECT decision FROM runs WHERE id=?", (ids[1],)).fetchone()[0] == REVIEW
    assert storage.billed_for_po(conn, "PO-5005") == pytest.approx(4200.0)


# ---------- duplicate rule: line items ----------

def _umbrella_bill(tmp_path, name, number, date, item):
    return write_pdf(tmp_path / name, ["INVOICE", "Umbrella Industrial Co", f"Invoice No: {number}", f"Date: {date}",
                                       "PO Reference: PO-5004", item, "Total 1000.00"])


def test_same_amount_and_po_with_different_line_items_is_not_held_as_duplicate(tmp_path, conn, ref):
    first = run_file(conn, ref, _umbrella_bill(tmp_path, "d1.pdf", "UD-1", "2026-11-20", "Consulting March 1000.00"))
    second = run_file(conn, ref, _umbrella_bill(tmp_path, "d2.pdf", "UD-2", "2026-11-22", "Hosting April 1000.00"))
    assert first.decision.decision == APPROVE
    assert "Possible duplicate" not in second.decision.reason
    assert "different line items" in check_detail(second, "Duplicate")


def test_same_amount_and_identical_line_items_is_still_held(tmp_path, conn, ref):
    run_file(conn, ref, _umbrella_bill(tmp_path, "e1.pdf", "UE-1", "2026-11-20", "Consulting March 1000.00"))
    second = run_file(conn, ref, _umbrella_bill(tmp_path, "e2.pdf", "UE-2", "2026-11-22", "Consulting March 1000.00"))
    assert second.decision.decision == REVIEW
    assert "Possible duplicate under a different invoice number" in second.decision.reason
