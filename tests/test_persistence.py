"""Persistent history: re-runs replace instead of duplicating, state survives restarts, held bills are replaced
by a corrected re-bill, approved bills are never overwritten, and old records expire."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from processor import config, pipeline, storage  # noqa: E402
from processor.rules import APPROVE, REVIEW  # noqa: E402

SAMPLES = config.SAMPLES_DIR


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def run(conn, name):
    return pipeline.process_invoice(SAMPLES / name, name, conn, storage.load_reference())


def rows(conn):
    return conn.execute("SELECT id, invoice_no, decision, total, revision FROM runs ORDER BY id").fetchall()


def write_invoice(path, lines):
    pdf = canvas.Canvas(str(path), pagesize=letter)
    y = 740
    for line in lines:
        pdf.drawString(60, y, line)
        y -= 22
    pdf.save()
    return path


def test_running_the_same_files_again_replaces_rows_instead_of_duplicating(tmp_path):
    conn = storage.connect(tmp_path / "h.db")
    for name in ("01_happy_path.pdf", "02_duplicate_resubmit.pdf", "06_missing_fields.pdf"):
        run(conn, name)
    first = rows(conn)
    second_outcome = run(conn, "01_happy_path.pdf")
    run(conn, "02_duplicate_resubmit.pdf")
    run(conn, "06_missing_fields.pdf")
    assert len(rows(conn)) == len(first) == 3
    assert second_outcome.decision.decision == APPROVE          # not rejected as a duplicate of itself
    assert storage.billed_for_po(conn, "PO-5001") == pytest.approx(1050.0)   # billed once, not twice
    assert conn.execute("SELECT revision FROM runs WHERE filename='01_happy_path.pdf'").fetchone()[0] == 2


def test_history_survives_a_restart(tmp_path):
    db = tmp_path / "h.db"
    conn = storage.connect(db)
    run(conn, "01_happy_path.pdf")
    conn.close()
    restarted = storage.connect(db)                             # a new process, a refreshed page
    assert len(rows(restarted)) == 1
    assert storage.billed_for_po(restarted, "PO-5001") == pytest.approx(1050.0)


def test_corrected_rebill_replaces_the_held_copy(tmp_path):
    conn = storage.connect(tmp_path / "h.db")
    run(conn, "10_math_mismatch.pdf")                           # Umbrella UM-311, held for review
    held = conn.execute("SELECT id, decision FROM runs").fetchone()
    assert held[1] == REVIEW

    corrected = write_invoice(tmp_path / "um311_corrected.pdf", [
        "Umbrella Industrial Co", "INVOICE", "Invoice No: UM-311", "Date: 2026-11-18", "PO Reference: PO-5004",
        "Currency: USD", "Gearbox units  7,000.00", "Subtotal: 7,000.00", "Tax: 300.00", "Total Due: 7,300.00"])
    pipeline.process_invoice(corrected, "um311_corrected.pdf", conn, storage.load_reference())

    all_rows = rows(conn)
    assert len(all_rows) == 1                                   # one bill, one row
    assert all_rows[0][0] == held[0]                            # the held row was replaced, not a new one
    assert all_rows[0][3] == pytest.approx(7300.0) and all_rows[0][4] == 2
    previous = storage.history(conn).iloc[0]
    assert '"decision": "REVIEW"' in previous["details"]        # the earlier decision is kept in the audit trail


def test_approved_bills_are_never_overwritten_by_a_resend(tmp_path):
    conn = storage.connect(tmp_path / "h.db")
    run(conn, "01_happy_path.pdf")
    resend = run(conn, "02_duplicate_resubmit.pdf")             # same number, same amount, different file
    assert resend.decision.decision == "REJECT"
    assert len(rows(conn)) == 2
    assert storage.billed_for_po(conn, "PO-5001") == pytest.approx(1050.0)


def test_records_expire_after_the_retention_period(tmp_path, monkeypatch):
    conn = storage.connect(tmp_path / "h.db")
    run(conn, "01_happy_path.pdf")
    old = (datetime.now() - timedelta(days=config.RUN_RETENTION_DAYS + 5)).strftime(storage.TS_FORMAT)
    conn.execute("UPDATE runs SET ts=?, updated_ts=?", (old, old))
    conn.commit()
    run(conn, "06_missing_fields.pdf")                          # a recent record
    conn.close()
    reopened = storage.connect(tmp_path / "h.db")               # opening the store purges expired records
    assert [r[1] for r in rows(reopened)] == [None]             # only the recent one (06 has no invoice number)
