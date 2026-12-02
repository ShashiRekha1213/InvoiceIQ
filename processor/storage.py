"""SQLite history and reference data.

The `runs` table is the system's memory. It survives restarts and browser refreshes, and it drives:
  * duplicate detection and PO balances (APPROVE rows count, REJECT rows do not);
  * the review queue (REVIEW rows are held until a person or a corrected bill replaces them).

Each stored row has one identity, so nothing is stored twice:
  * the same file sent again (same content hash) replaces its own row, so a fresh batch run is idempotent;
  * a new copy of a bill that is still under review (same vendor and invoice number) replaces the held row;
  * APPROVE and REJECT rows are never overwritten, because they are money decisions already taken.
Rows older than RUN_RETENTION_DAYS are purged automatically when the database is opened.
"""
from __future__ import annotations

import re
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from . import config
from .extractor import norm_key

TS_FORMAT = "%Y-%m-%d %H:%M:%S"
COLUMNS = {
    "ts": "TEXT", "filename": "TEXT", "vendor": "TEXT", "invoice_no": "TEXT", "invoice_date": "TEXT",
    "po": "TEXT", "currency": "TEXT", "total": "REAL", "decision": "TEXT", "reason": "TEXT", "details": "TEXT",
    "file_hash": "TEXT", "bill_key": "TEXT", "revision": "INTEGER", "updated_ts": "TEXT",
}


@dataclass
class Reference:
    vendors: pd.DataFrame
    pos: pd.DataFrame


def load_reference() -> Reference:
    vendors = pd.read_csv(config.DATA_DIR / "vendors.csv")
    pos = pd.read_csv(config.DATA_DIR / "pos.csv")
    return Reference(vendors, pos)


def reference_available() -> bool:
    return (config.DATA_DIR / "vendors.csv").exists() and (config.DATA_DIR / "pos.csv").exists()


def connect(path=None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or config.DB_PATH)
    cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
    conn.execute(f"CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
    existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    for name, kind in COLUMNS.items():                      # migrate databases created by older versions
        if name not in existing:
            conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {kind}")
    conn.execute("CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, "
                 "ts TEXT, actor TEXT, action TEXT, note TEXT, vendor TEXT, category TEXT, "
                 "system_decision TEXT, system_reason TEXT)")
    if "employee_code" not in {r[1] for r in conn.execute("PRAGMA table_info(reviews)")}:
        conn.execute("ALTER TABLE reviews ADD COLUMN employee_code TEXT")
    conn.commit()
    purge_expired(conn)
    return conn


def purge_expired(conn) -> int:
    """Forget records that have not been touched for RUN_RETENTION_DAYS. Returns how many were removed."""
    cutoff = (datetime.now() - timedelta(days=config.RUN_RETENTION_DAYS)).strftime(TS_FORMAT)
    removed = conn.execute("DELETE FROM runs WHERE COALESCE(updated_ts, ts) < ?", (cutoff,)).rowcount
    conn.execute("DELETE FROM reviews WHERE ts < ?", (cutoff,))
    conn.commit()
    return removed


def bill_key(vendor: str | None, invoice_no: str | None) -> str | None:
    if not (vendor and invoice_no):
        return None
    return f"{norm_key(vendor)}|{norm_key(invoice_no)}"


def save_run(conn, filename: str, fields: dict, result, method: str, file_hash: str | None = None) -> int:
    """Store a decision, replacing the row this bill or file already has. Returns the row id."""
    now = datetime.now().strftime(TS_FORMAT)
    vendor = result.summary.get("vendor_resolved") or fields.get("vendor")
    key = bill_key(vendor, fields.get("invoice_no"))

    target = None
    if file_hash:
        target = conn.execute("SELECT id, decision, ts, revision, details FROM runs WHERE file_hash=? "
                              "ORDER BY id DESC LIMIT 1", (file_hash,)).fetchone()
    if target is None and key:
        target = conn.execute("SELECT id, decision, ts, revision, details FROM runs WHERE bill_key=? "
                              "AND decision='REVIEW' ORDER BY id DESC LIMIT 1", (key,)).fetchone()

    details = {"fields": fields, "checks": result.checks, "questions": result.questions,
               "reasons": result.reasons, "next_action": result.next_action,
               "summary": result.summary, "extraction": method,
               "auto_approved": result.summary.get("auto_approved", False),
               "reasoning": result.reasoning, "reasoning_engine": result.reasoning_engine,
               "vendor_draft": result.vendor_draft, "draft_engine": result.draft_engine,
               "revisions": []}
    total = fields.get("total")
    if total is not None and fields.get("document_type") == "credit_note":
        total = -abs(total)                                  # a credit reduces what the PO has been billed
    row = (now, filename, vendor, fields.get("invoice_no"), fields.get("date"),
           result.summary.get("po") or fields.get("po"), fields.get("currency"), total,
           result.decision, result.reason)
    if target is not None:
        run_id, old_decision, old_ts, old_revision, old_details = target
        previous = json.loads(old_details or "{}").get("revisions", [])
        details["revisions"] = (previous + [{"decision": old_decision, "ts": old_ts}])[-5:]
        conn.execute(
            "UPDATE runs SET ts=?, filename=?, vendor=?, invoice_no=?, invoice_date=?, po=?, currency=?, total=?, "
            "decision=?, reason=?, details=?, file_hash=?, bill_key=?, revision=?, updated_ts=? WHERE id=?",
            (*row, json.dumps(details), file_hash, key, (old_revision or 1) + 1, now, run_id))
        conn.commit()
        return run_id

    cursor = conn.execute(
        "INSERT INTO runs(ts,filename,vendor,invoice_no,invoice_date,po,currency,total,decision,reason,details,"
        "file_hash,bill_key,revision,updated_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (*row, json.dumps(details), file_hash, key, 1, now))
    conn.commit()
    return cursor.lastrowid


def history(conn) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM runs ORDER BY id DESC", conn)


def _exclude_clause(exclude_hash: str | None) -> tuple[str, tuple]:
    """Used so a file being re-run does not count its own previous record against itself."""
    if exclude_hash:
        return " AND (file_hash IS NULL OR file_hash != ?)", (exclude_hash,)
    return "", ()


def prior_runs(conn, exclude_hash: str | None = None) -> pd.DataFrame:
    """Earlier runs that still count for duplicate detection (rejected ones do not)."""
    extra, params = _exclude_clause(exclude_hash)
    return pd.read_sql(f"SELECT * FROM runs WHERE decision != 'REJECT'{extra}", conn, params=params)


def billed_for_po(conn, po_number: str, exclude_hash: str | None = None) -> float:
    extra, params = _exclude_clause(exclude_hash)
    row = conn.execute(f"SELECT COALESCE(SUM(total), 0) FROM runs WHERE po=? AND decision='APPROVE'{extra}",
                       (po_number, *params)).fetchone()
    return float(row[0])


def pending_for_po(conn, po_number: str, exclude_hash: str | None = None) -> float:
    extra, params = _exclude_clause(exclude_hash)
    row = conn.execute(f"SELECT COALESCE(SUM(total), 0) FROM runs WHERE po=? AND decision='REVIEW'{extra}",
                       (po_number, *params)).fetchone()
    return float(row[0])


def reset(conn) -> None:
    conn.execute("DELETE FROM runs")
    conn.execute("DELETE FROM reviews")
    conn.execute("DELETE FROM sqlite_sequence WHERE name='runs'")
    conn.commit()


# --------------------------------------------------------------------------- review queue and reviewer learning
REVIEW_ACTIONS = ("claim", "comment", "approve", "reject")


def failing_category(details_json: str | None) -> str:
    """The rules that did not pass, e.g. 'Amount+PO match'. Used to group similar exceptions."""
    checks = json.loads(details_json or "{}").get("checks", [])
    names = sorted({c["check"] for c in checks if c.get("status") != "pass"})
    return "+".join(names) or "none"


def open_queue(conn) -> pd.DataFrame:
    """Bills held for a person, newest first. A bill leaves the queue once a reviewer approves or rejects it."""
    return pd.read_sql("SELECT * FROM runs WHERE decision='REVIEW' ORDER BY id DESC", conn)




def record_action(conn, run_id: int, action: str, actor: str, note: str = "", *, employee_code: str | None = None) -> None:
    """Append one reviewer action to the audit trail. Approve and reject also settle the held bill.
    The name and employee code are self-reported, not authenticated."""
    if action not in REVIEW_ACTIONS:
        raise ValueError(f"unknown action '{action}'")
    actor = (actor or "").strip()
    employee_code = (employee_code or "").strip().upper()
    if not actor or len(actor) > 100:
        raise ValueError("Enter a valid reviewer name")
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{1,39}", employee_code):
        raise ValueError("Enter a valid employee code (2–40 letters, digits, hyphens or underscores)")
    if action in ("approve", "reject") and not note.strip():
        raise ValueError("Enter review remarks before deciding")
    row = conn.execute("SELECT vendor, decision, reason, details FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"run #{run_id} does not exist")
    vendor, decision, reason, details = row
    if action in ("approve", "reject") and decision != "REVIEW":
        raise ValueError(f"run #{run_id} is already {decision}; only held bills can be decided")
    if action == "approve":
        _check_po_capacity(conn, run_id, details)
    now = datetime.now().strftime(TS_FORMAT)
    conn.execute("INSERT INTO reviews(run_id, ts, actor, action, note, vendor, category, system_decision, system_reason, employee_code) "
                 "VALUES(?,?,?,?,?,?,?,?,?,?)",
                 (run_id, now, actor, action, note.strip(), vendor, failing_category(details), decision, reason, employee_code))
    if action in ("approve", "reject"):
        new_decision = "APPROVE" if action == "approve" else "REJECT"
        verdict = f"Reviewed by {actor}: {new_decision.lower()}d" + (f" - {note.strip()}" if note.strip() else "")
        payload = json.loads(details or "{}")
        payload["reviewed_by"] = actor
        payload["reviewer_employee_code"] = employee_code
        conn.execute("UPDATE runs SET decision=?, reason=?, details=?, updated_ts=? WHERE id=?",
                     (new_decision, verdict, json.dumps(payload), now, run_id))
    conn.commit()


def _check_po_capacity(conn, run_id: int, details_json: str | None) -> None:
    """Approving a bill must not take its PO past its amount. Held bills do not count against the PO until approved,
    so several held bills on one PO are checked one by one, as each is approved."""
    details = json.loads(details_json or "{}")
    fields = details.get("fields") or {}
    total = fields.get("total")
    po_number = (details.get("summary") or {}).get("po")
    if total is None or total <= 0 or not po_number or fields.get("document_type") == "credit_note":
        return                                               # credits reduce the balance, so they cannot over-bill
    ref = load_reference()
    found = ref.pos[ref.pos.po_number == po_number]
    if found.empty:
        return
    po_amount = float(found.iloc[0].amount)
    billed = billed_for_po(conn, po_number)
    if billed + total > po_amount * (1 + config.TOLERANCE):
        raise ValueError(f"Approving run #{run_id} would take {po_number} to {billed + total:,.2f} against a PO of "
                         f"{po_amount:,.2f}. Reject it, or amend the PO first.")


def history_for_run(conn, run_id: int) -> pd.DataFrame:
    return pd.read_sql("SELECT ts, actor, employee_code, action, note FROM reviews WHERE run_id=? ORDER BY id", conn, params=(run_id,))


def similar_cases(conn, vendor: str | None, category: str) -> dict:
    """What reviewers decided before for the same vendor and the same kind of exception."""
    if not vendor:
        return {"approved": 0, "rejected": 0, "notes": []}
    rows = pd.read_sql("SELECT action, note FROM reviews WHERE vendor=? AND category=? "
                       "AND action IN ('approve','reject') ORDER BY id DESC LIMIT 50", conn, params=(vendor, category))
    return {"approved": int((rows.action == "approve").sum()), "rejected": int((rows.action == "reject").sum()),
            "notes": [n for n in rows.note if n][:5]}


def pattern_suggestion(cases: dict) -> str | None:
    """Only a suggestion for a person to consider. Nothing is changed automatically."""
    if cases["approved"] >= 3 and cases["rejected"] == 0:
        return (f"Reviewers approved {cases['approved']} earlier bills from this vendor with the same exception. "
                "Consider a standing rule for it - a person must still decide that.")
    if cases["rejected"] >= 3 and cases["approved"] == 0:
        return (f"Reviewers rejected {cases['rejected']} earlier bills from this vendor with the same exception. "
                "Consider adding this vendor to a watch list.")
    return None
