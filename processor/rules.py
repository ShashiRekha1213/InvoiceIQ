"""Stages 3-4 - validate the invoice against procurement data and decide.

The decision is made only by the deterministic rules below, never by an LLM. Every rule records a
check (pass / warn / fail) so the outcome is fully explainable. APPROVE is automatic: when every
check passes, no human is involved. REVIEW and REJECT go to a person, and the explanation for them
is written by reasoner.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
import json
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher

import pandas as pd

from . import config, fx, storage
from .extractor import norm_key, ocr_key
from .reader import ReadResult

APPROVE, REVIEW, REJECT = "APPROVE", "REVIEW", "REJECT"
SEVERITY = [APPROVE, REVIEW, REJECT]
REQUIRED = ("vendor", "invoice_no", "date", "total")
LEGAL_SUFFIX = re.compile(r"\b(ltd|limited|inc|incorporated|llc|corp|corporation|co|company|plc|gmbh|pvt|private)\b", re.I)

NEXT_ACTION = {
    APPROVE: "Post to ERP and schedule payment.",
    REVIEW: "Route to an AP clerk; answer the open questions before payment.",
    REJECT: "Do not pay. Notify the vendor and procurement.",
}


@dataclass
class Decision:
    decision: str = APPROVE
    reasons: list[str] = field(default_factory=list)       # rule-by-rule audit trail
    checks: list[dict] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    reasoning: str | None = None                            # LLM-written explanation (REVIEW / REJECT only)
    reasoning_engine: str = ""                              # which engine wrote it, or why it was not written
    vendor_draft: str | None = None                         # draft email to the vendor (REVIEW / REJECT)
    draft_engine: str = ""

    @property
    def reason(self) -> str:
        return self.reasoning or "; ".join(self.reasons)

    @property
    def next_action(self) -> str:
        return NEXT_ACTION[self.decision]

    def add(self, name: str, status: str, detail: str, escalate: str | None = None, reason: str | None = None):
        """Record a check; `escalate` raises the overall decision to REVIEW/REJECT."""
        self.checks.append({"check": name, "status": status, "detail": detail})
        if escalate:
            if SEVERITY.index(escalate) > SEVERITY.index(self.decision):
                self.decision = escalate
            self.reasons.append(reason or detail)

    def ask(self, question: str):
        self.questions.append(question)


# --------------------------------------------------------------------------- helpers
def vendor_key(name: str) -> str:
    return norm_key(LEGAL_SUFFIX.sub("", name or ""))


def resolve_vendor(name: str | None, vendors: pd.DataFrame):
    """Return (row, match_type). match_type: exact | normalised | fuzzy | none."""
    if not name:
        return None, "none"
    for _, row in vendors.iterrows():
        if row.vendor.lower() == name.lower():
            return row, "exact"
    target = vendor_key(name)
    for _, row in vendors.iterrows():
        if vendor_key(row.vendor) == target:
            return row, "normalised"
    scored = [(SequenceMatcher(None, target, vendor_key(row.vendor)).ratio(), row) for _, row in vendors.iterrows()]
    best = max(scored, key=lambda pair: pair[0], default=(0, None))
    return (best[1], "fuzzy") if best[0] >= config.VENDOR_FUZZY_THRESHOLD else (None, "none")


def parse_date(value: str | None) -> date | None:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date() if value else None
    except ValueError:
        return None


# --------------------------------------------------------------------------- individual rules
def check_document(d: Decision, read: ReadResult, warnings: list[str]):
    for problem in read.warnings:
        d.add("Page coverage", "fail", problem, REVIEW, problem)
        d.ask("Please send a readable copy of the page(s) that could not be read.")
    if read.mode == "ocr":
        _check_ocr_quality(d, read)
    for warning in warnings:
        d.add("Extraction check", "fail", warning, REVIEW, warning)
        d.ask("Please confirm the extracted values against the original PDF.")


def _check_ocr_quality(d: Decision, read: ReadResult):
    confidence = read.confidence
    detail = f" (mean word confidence {confidence:.0f}%)" if confidence is not None else ""
    threshold = config.OCR_AUTO_APPROVE_MIN_CONFIDENCE
    if confidence is not None and confidence < config.OCR_TOO_BLURRY_BELOW:
        d.add("Source quality", "fail", f"Scan is too blurry to trust{detail}", REVIEW, "Scan too blurry to trust" + detail)
        d.ask("Request a clean, higher-resolution copy of this invoice from the vendor.")
    elif threshold is not None and confidence is not None and confidence >= threshold:
        d.add("Source quality", "pass", f"OCR confidence{detail} meets the auto-approve threshold of {threshold:.0f}%")
        d.summary["ocr_auto_accepted"] = True
    else:
        d.add("Source quality", "warn", f"Read via OCR{detail}; human verification required",
              REVIEW, "OCR-sourced data needs human verification")


def check_required(d: Decision, f: dict):
    missing = [k for k in REQUIRED if not f.get(k)]
    if missing:
        d.add("Required fields", "fail", "Missing: " + ", ".join(missing), REVIEW, "Missing " + ", ".join(missing))
        for key in missing:
            d.ask(f"What is the {key.replace('_', ' ')} on this invoice?")
    else:
        d.add("Required fields", "pass", "Vendor, invoice number, date and total are present")


def check_date(d: Decision, f: dict):
    invoice_date = parse_date(f.get("date"))
    if not f.get("date"):
        return
    if invoice_date is None:
        d.add("Invoice date", "fail", f"'{f['date']}' is not a valid date", REVIEW, "Invalid invoice date")
        return
    today = date.today()
    age = (today - invoice_date).days
    if invoice_date > today + timedelta(days=config.FUTURE_DATE_GRACE_DAYS):
        d.add("Invoice date", "fail", f"{invoice_date} is in the future", REVIEW, "Invoice is future-dated")
        d.ask("Why is this invoice dated in the future? Ask the vendor to reissue it.")
    elif age > config.MAX_INVOICE_AGE_DAYS:
        d.add("Invoice date", "fail", f"{age} days old (limit {config.MAX_INVOICE_AGE_DAYS})", REVIEW, "Invoice is stale")
        d.ask("Is this a late submission? Confirm the liability is still valid.")
    else:
        d.add("Invoice date", "pass", f"{invoice_date} ({age} days old)")


def check_arithmetic(d: Decision, f: dict):
    total, tax = f.get("total"), f.get("tax")
    if total is None:
        return
    if is_credit(f):                       # credit notes are checked by check_credit
        return
    if total <= 0:
        d.add("Amount sign", "fail", f"Total {total:,.2f} is zero or negative", REVIEW, "Non-positive total")
        d.ask("Is this a credit note? If so, name the invoice it reverses.")
        return
    items_sum = round(sum(i["amount"] for i in f.get("line_items", [])), 2)   # discounts are negative lines
    subtotal = f.get("subtotal")
    if subtotal is None and items_sum:
        subtotal = items_sum
    if subtotal is None:
        d.add("Arithmetic", "warn", "No subtotal or line items to verify the total against")
        return
    problems = []
    if f.get("subtotal") is not None and items_sum and abs(items_sum - f["subtotal"]) > config.MATH_TOLERANCE:
        problems.append(f"line items add to {items_sum:,.2f} but subtotal is {f['subtotal']:,.2f}")
    expected = subtotal + (tax or 0.0)
    if abs(expected - total) > config.MATH_TOLERANCE:
        tax_part = f" + tax {tax:,.2f}" if tax is not None else ""
        problems.append(f"subtotal {subtotal:,.2f}{tax_part} = {expected:,.2f}, but total is {total:,.2f}")
    if problems:
        d.add("Arithmetic", "fail", "; ".join(problems), REVIEW, "Invoice arithmetic does not add up")
        d.ask("Ask the vendor to confirm the correct subtotal, tax and total.")
    else:
        d.add("Arithmetic", "pass", f"Subtotal {subtotal:,.2f} + tax {(tax or 0):,.2f} = total {total:,.2f}")


def is_credit(f: dict) -> bool:
    return f.get("document_type") == "credit_note" or (f.get("total") is not None and f["total"] < 0)


def check_tax_rate(d: Decision, f: dict):
    """The tax must be the rate the invoice prints. Only checked when the rate and both amounts are present."""
    rate, tax, subtotal = f.get("tax_rate"), f.get("tax"), f.get("subtotal")
    if rate is None or tax is None or not subtotal:
        return
    actual = tax / subtotal * 100
    if abs(actual - rate) > config.TAX_RATE_TOLERANCE_PCT:
        d.add("Tax rate", "fail", f"Tax {tax:,.2f} is {actual:.2f}% of the subtotal, but the invoice prints {rate:g}%",
              REVIEW, "Tax does not match the printed rate")
        d.ask("Ask the vendor to confirm the tax rate and the tax amount.")
    else:
        d.add("Tax rate", "pass", f"Tax is {actual:.2f}% of the subtotal, matching the printed {rate:g}%")


def check_credit(d: Decision, f: dict, vendor_name: str | None, conn, exclude=None):
    """A credit note reverses an approved invoice. It is never auto-approved: it changes what the PO has billed."""
    if not is_credit(f) or f.get("total") is None:
        return
    amount = abs(f["total"])
    target = f.get("credit_against")
    if not target:
        d.add("Credit note", "fail", f"Credit of {amount:,.2f} does not name the invoice it reverses",
              REVIEW, "Credit note does not name the invoice it reverses")
        d.ask("Which invoice does this credit note reverse?")
        return
    prior = storage.prior_runs(conn, exclude)
    earlier = prior[(prior.vendor == vendor_name) & (prior.decision == APPROVE)
                    & (prior.invoice_no.map(norm_key) == norm_key(target))] if vendor_name else prior.iloc[0:0]
    if earlier.empty:
        d.add("Credit note", "fail", f"Credit references {target}, which has no approved invoice on record for this vendor",
              REVIEW, f"Credit references unknown invoice {target}")
        d.ask(f"Is {target} an invoice we have paid? Confirm the reference with the vendor.")
        return
    original = earlier.iloc[0]
    if original.total is not None and amount > original.total + 0.005:
        d.add("Credit note", "fail", f"Credit {amount:,.2f} is larger than invoice {target} ({original.total:,.2f})",
              REVIEW, "Credit exceeds the invoice it reverses")
        d.ask("Credit notes cannot exceed the invoice they reverse. Ask the vendor to correct it.")
        return
    d.add("Credit note", "warn", f"Credit {amount:,.2f} reverses approved invoice {target} (run #{original.id}); "
          "the PO balance will be reduced", REVIEW, f"Credit note against {target} needs a person to confirm")
    d.ask(f"Confirm the credit of {amount:,.2f} against {target} before it reduces the PO balance.")
    d.summary["credit_against"] = target


def check_vendor(d: Decision, f: dict, vendors: pd.DataFrame):
    row, kind = resolve_vendor(f.get("vendor"), vendors)
    if not f.get("vendor"):
        return None
    if row is None:
        d.add("Vendor", "fail", f"'{f['vendor']}' is not in the vendor master", REVIEW, "Unknown vendor")
        d.ask("Is this a new vendor? Procurement must onboard it before payment.")
        return None
    if kind == "fuzzy":
        d.add("Vendor", "fail", f"'{f['vendor']}' is similar to '{row.vendor}' but not an exact match",
              REVIEW, "Vendor name does not match the vendor master")
        d.ask(f"Is '{f['vendor']}' the same company as '{row.vendor}'?")
        return None
    if row.status != "approved":
        d.add("Vendor", "fail", f"{row.vendor} status is '{row.status}'", REJECT, "Vendor is not approved")
        return row
    note = "Approved vendor" if kind == "exact" else f"Approved vendor (name variant '{f['vendor']}' matched to '{row.vendor}')"
    d.add("Vendor", "pass" if kind == "exact" else "warn", note)
    d.summary["vendor_resolved"] = row.vendor
    return row


def _descriptions(items) -> frozenset:
    return frozenset(" ".join(str(i.get("description", "")).lower().split()) for i in (items or [])
                     if isinstance(i, dict) and i.get("description"))


def _line_descriptions(details: dict) -> frozenset:
    return _descriptions((details.get("fields") or {}).get("line_items"))


def check_duplicate(d: Decision, f: dict, vendor_name: str | None, conn, exclude=None):
    if not (f.get("invoice_no") and vendor_name):
        return
    prior = storage.prior_runs(conn, exclude)
    same_vendor = prior[prior.vendor == vendor_name]
    same_number = same_vendor[same_vendor.invoice_no.map(norm_key) == norm_key(f["invoice_no"])]
    if same_number.empty:
        # Same number once OCR-like characters are corrected (O vs 0, I vs 1): a re-scan, not a new bill.
        same_number = same_vendor[same_vendor.invoice_no.map(ocr_key) == ocr_key(f["invoice_no"])]
        if not same_number.empty:
            earlier = same_number.iloc[0]
            d.add("Duplicate", "fail",
                  f"Invoice number reads like run #{earlier.id} ({earlier.invoice_no}) once OCR errors are corrected",
                  REVIEW, "Possible duplicate: invoice number differs only by OCR-like characters")
            d.ask(f"Is this a re-scan of {earlier.invoice_no}? Check the original PDF before paying.")
            return

    if not same_number.empty:
        earlier = same_number.iloc[0]
        if f.get("total") is not None and earlier.total is not None and abs(abs(earlier.total) - abs(f["total"])) > 0.005:
            d.add("Duplicate", "fail",
                  f"Invoice number matches run #{earlier.id} but the amount differs ({earlier.total:,.2f} vs {f['total']:,.2f})",
                  REVIEW, "Invoice number reused with a different amount")
            d.ask("Is this a corrected invoice? Confirm with the vendor and cancel the earlier one if so.")
        elif earlier.decision == REVIEW:
            # Same bill, still held for a person: this copy replaces the held row instead of duplicating it.
            d.add("Duplicate", "warn", f"Same bill is already under review (run #{earlier.id}); this copy replaces it",
                  REVIEW, "Bill re-sent while still under review - replaces the held copy")
        else:
            d.add("Duplicate", "fail", f"Matches earlier run #{earlier.id} ({earlier.invoice_no})",
                  REJECT, "Duplicate of an already processed invoice")
        return

    if f.get("total") is not None and f.get("invoice_no"):
        others = prior[prior.vendor != vendor_name]
        clash = others[others.invoice_no.map(norm_key) == norm_key(f["invoice_no"])]
        clash = clash[(clash.total.abs() - abs(f["total"])).abs() < 0.005] if not clash.empty else clash
        if not clash.empty:
            other = clash.iloc[0]
            d.add("Duplicate", "fail",
                  f"Same invoice number and amount already billed under another vendor name ({other.vendor}, run #{other.id})",
                  REVIEW, "Same invoice billed under a different vendor name - possible duplicate or impersonation")
            d.ask(f"Did {other.vendor} already send this invoice? Check with both vendors before paying.")
            return

    window = timedelta(days=config.POSSIBLE_DUPLICATE_WINDOW_DAYS)
    this_date = parse_date(f.get("date"))
    for _, earlier in same_vendor.iterrows():
        other_date = parse_date(earlier.invoice_date)
        close_in_time = this_date and other_date and abs(this_date - other_date) <= window
        if (f.get("total") is not None and earlier.total is not None and abs(abs(earlier.total) - abs(f["total"])) < 0.005
                and earlier.po == f.get("po") and close_in_time):
            other_items = _line_descriptions(json.loads(earlier.details or "{}"))
            this_items = _descriptions(f.get("line_items"))
            if this_items and other_items and this_items != other_items:
                d.add("Duplicate", "pass",
                      f"Same vendor, PO and amount as run #{earlier.id} ({earlier.invoice_no}), but different line items - not a duplicate")
                continue
            d.add("Duplicate", "fail",
                  f"Same vendor, PO, amount and date window as run #{earlier.id} ({earlier.invoice_no}) under a new number",
                  REVIEW, "Possible duplicate under a different invoice number")
            d.ask(f"Is this a re-bill of {earlier.invoice_no}? Confirm with the vendor.")
            return
    d.add("Duplicate", "pass", "No earlier invoice with this number, or lookalike amount, for this vendor")


def propose_po(d: Decision, f: dict, vendor_name: str | None, ref: storage.Reference, conn, exclude=None):
    """No PO on the invoice: look for open POs of the vendor that fit the amount, but never auto-approve."""
    total = f.get("total")
    if not vendor_name or total is None:
        d.add("PO match", "fail", "No PO reference on the invoice", REVIEW, "PO reference missing")
        d.ask("Which purchase order does this invoice relate to?")
        return
    candidates = []
    for _, po in ref.pos[(ref.pos.vendor == vendor_name) & (ref.pos.status == "open")].iterrows():
        remaining = po.amount - storage.billed_for_po(conn, po.po_number, exclude)
        if remaining * (1 - config.TOLERANCE) <= total <= remaining * (1 + config.TOLERANCE):
            candidates.append((po.po_number, remaining))
    if len(candidates) == 1:
        number, remaining = candidates[0]
        d.add("PO match", "warn", f"No PO on invoice. {number} is the only open {vendor_name} PO whose balance "
              f"({remaining:,.2f}) fits {total:,.2f}", REVIEW, f"PO reference missing - likely {number}")
        d.ask(f"Confirm this invoice belongs to {number}.")
        d.summary["proposed_po"] = number
    elif candidates:
        names = ", ".join(n for n, _ in candidates)
        d.add("PO match", "fail", f"No PO on invoice and several open POs fit the amount: {names}",
              REVIEW, "PO reference missing and ambiguous")
        d.ask(f"Which of these POs applies: {names}?")
    else:
        d.add("PO match", "fail", f"No PO on invoice and no open {vendor_name} PO fits {total:,.2f}",
              REVIEW, "PO reference missing and no match found")
        d.ask("Which purchase order does this invoice relate to?")


def check_po(d: Decision, f: dict, vendor_name: str | None, vendor_row, ref: storage.Reference, conn, exclude=None):
    if not f.get("po"):
        return propose_po(d, f, vendor_name, ref, conn, exclude)
    found = ref.pos[ref.pos.po_number == f["po"]]
    if found.empty:
        d.add("PO match", "fail", f"{f['po']} not found", REVIEW, "PO not found")
        d.ask("Please confirm the PO number with the vendor.")
        return
    po = found.iloc[0]
    d.summary["po"] = po.po_number
    if vendor_name and po.vendor != vendor_name:
        d.add("PO match", "fail", f"{po.po_number} belongs to {po.vendor}", REVIEW, "PO/vendor mismatch")
        d.ask("The PO is registered to another vendor. Was it quoted incorrectly?")
        return
    if po.status != "open":
        d.add("PO match", "fail", f"{po.po_number} is {po.status}", REVIEW, f"PO is {po.status}")
        d.ask("Procurement must reopen the PO or raise a new one.")
        return
    if f.get("currency") and f["currency"] != po.currency:
        detail = f"Invoice is in {f['currency']}, PO is in {po.currency}"
        converted = fx.convert(f.get("total"), f["currency"], po.currency)
        if converted is not None:
            left = po.amount - storage.billed_for_po(conn, po.po_number, exclude)
            verdict = "fits" if left * (1 - config.TOLERANCE) <= converted <= left * (1 + config.TOLERANCE) else "does not fit"
            detail += (f"; at the indicative rate that is {converted:,.2f} {po.currency}, which {verdict} "
                       f"the remaining balance of {left:,.2f}")
        d.add("Currency", "fail", detail, REVIEW, "Currency mismatch")
        d.ask("Confirm the agreed currency and exchange rate with the vendor.")
        return

    billed = storage.billed_for_po(conn, po.po_number, exclude)
    pending = storage.pending_for_po(conn, po.po_number, exclude)
    remaining = po.amount - billed
    d.summary.update(po_amount=float(po.amount), po_billed=billed, po_remaining=remaining, po_pending_review=pending)
    d.add("PO match", "pass", f"{po.po_number} open. Amount {po.amount:,.2f}, billed {billed:,.2f}, remaining {remaining:,.2f}")

    total = f.get("total")
    if total is None or total <= 0 or is_credit(f):          # credit notes are checked by check_credit
        return
    tol = config.TOLERANCE
    if total > remaining * (1 + tol):
        d.add("Amount", "fail", f"Invoice {total:,.2f} exceeds remaining balance {remaining:,.2f} by more than {tol:.0%}",
              REVIEW, "Over-billing vs PO remaining balance")
        d.ask("Vendor should confirm this charge or procurement should amend the PO.")
    elif total >= remaining * (1 - tol):
        d.add("Amount", "pass", f"{total:,.2f} matches remaining {remaining:,.2f} (within {tol:.0%})")
    else:
        d.add("Amount", "warn", f"Partial billing: {total:,.2f}; {remaining - total:,.2f} of the PO stays open")
        d.summary["partial_note"] = f"Partial billing, {remaining - total:,.2f} of the PO is still open"


# --------------------------------------------------------------------------- entry point
def evaluate(fields: dict, read: ReadResult, warnings: list[str], ref: storage.Reference, conn,
             exclude_hash: str | None = None) -> Decision:
    """`exclude_hash` is the file's own content hash, so a re-run never counts its previous record against itself."""
    d = Decision()
    if read.error:
        d.add("Readable document", "fail", read.error, REVIEW, read.error)
        d.ask("Please provide a text-based PDF or install Tesseract for OCR.")
        d.summary["auto_approved"] = False
        return d

    check_document(d, read, warnings)
    check_required(d, fields)
    check_date(d, fields)
    check_arithmetic(d, fields)
    check_tax_rate(d, fields)
    vendor_row = check_vendor(d, fields, ref.vendors)
    vendor_name = None if vendor_row is None else vendor_row.vendor
    check_duplicate(d, fields, vendor_name, conn, exclude_hash)
    check_credit(d, fields, vendor_name, conn, exclude_hash)
    check_po(d, fields, vendor_name, vendor_row, ref, conn, exclude_hash)

    d.summary["auto_approved"] = d.decision == APPROVE
    if d.decision == APPROVE:
        note = d.summary.get("partial_note")
        d.reasons = ["All checks passed" + (f" - {note}" if note else "")]
        d.summary["approval"] = "Automatic - every rule passed, no human review needed"
        due = _due_date(fields, vendor_row)
        if due:
            d.summary["due_date"] = due
    return d


def _due_date(fields: dict, vendor_row) -> str | None:
    invoice_date = parse_date(fields.get("date"))
    if invoice_date is None or vendor_row is None:
        return None
    return (invoice_date + timedelta(days=int(vendor_row.terms_days))).isoformat()
