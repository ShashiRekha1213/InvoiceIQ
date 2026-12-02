"""Glue: read -> split -> extract -> (vision) -> validate -> explain -> draft -> save.

Every stage reports to `on_stage` as it happens, so the UI can show a live agent trace:
  on_stage("read" | "extract" | "validate", payload)  - the stage results
  on_stage("note", text)                              - one line of the agent's reasoning, as it happens
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config, drafts, extractor, reader, reasoner, rules, splitter, storage, vision

KEY_FIELDS = ("invoice_no", "total")


@dataclass
class Outcome:
    filename: str
    read: reader.ReadResult
    extraction: extractor.Extraction
    decision: rules.Decision
    run_id: int


def _bytes_of(source) -> bytes:
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):                        # Streamlit upload
        return source.getvalue()
    position = source.tell()
    source.seek(0)
    data = source.read()
    source.seek(position)
    return data


def _merge_vision(extraction: extractor.Extraction, ai_fields: dict, engine: str) -> None:
    """Vision values fill gaps and are flagged. Disagreements are flagged too. Nothing is auto-accepted."""
    for key in ("invoice_no", "total", "date", "po"):
        ai_value = ai_fields.get(key)
        if ai_value is None:
            continue
        current = extraction.fields.get(key)
        label = key.replace("_", " ")
        if current is None:
            extraction.fields[key] = ai_value
            extraction.warnings.append(f"The {label} was read from the page image by {engine} - confirm it against the PDF")
        elif key == "total" and abs(current - ai_value) > 0.005:
            extraction.warnings.append(f"{engine} reads the total as {ai_value:,.2f} but OCR reads {current:,.2f} - confirm")
        elif key != "total" and str(current).casefold() != str(ai_value).casefold():
            extraction.warnings.append(f"{engine} reads {label} as {ai_value} but text extraction reads {current} - confirm")


def _run_stages(read: reader.ReadResult, text: str | None, filename: str, digest: str, data: bytes | None,
                conn, ref: storage.Reference, notify: Callable, allow_vision: bool) -> Outcome:
    if read.mode == "ocr" and read.confidence is not None:
        notify("note", f"OCR read the page with {read.confidence:.0f}% mean word confidence")
    if text:
        extraction = extractor.extract(text, known_vendors=list(ref.vendors.vendor))
    else:
        extraction = extractor.Extraction(extractor.clean_fields({}), "n/a (no text)")
    notify("note", f"Extraction engine: {extraction.method}")
    if extraction.warnings:
        notify("note", f"{len(extraction.warnings)} cross-check(s) raised: " + "; ".join(extraction.warnings[:2]))

    needs_eyes = read.mode == "ocr" and (
        any(extraction.fields.get(k) is None for k in KEY_FIELDS)
        or (read.confidence or 0) < config.VISION_BELOW_CONFIDENCE
        or bool(extraction.warnings))
    if allow_vision and data and needs_eyes and config.gemini_key():
        notify("note", "OCR is unsure - asking the vision model to read the page image")
        got = vision.read_pages(data)
        if got:
            ai_fields, engine = extractor.clean_fields(got[0]), got[1]
            _merge_vision(extraction, ai_fields, engine)
            notify("note", f"{engine} gave a second reading; its values are flagged for confirmation")
        else:
            notify("note", "No vision engine answered - continuing with OCR and rules")
    notify("extract", extraction)

    decision = rules.evaluate(extraction.fields, read, extraction.warnings, ref, conn, exclude_hash=digest)
    for check in decision.checks:
        if check["status"] != "pass":
            notify("note", f"Rule '{check['check']}': {check['status'].upper()} - {check['detail']}")
    notify("validate", decision)

    reasoner.explain(decision, extraction.fields)
    notify("note", f"Explanation: {decision.reasoning_engine}")
    drafts.draft_reply(decision, extraction.fields, ref)
    if decision.vendor_draft:
        notify("note", f"Vendor draft written ({decision.draft_engine})")

    run_id = storage.save_run(conn, filename, extraction.fields, decision, extraction.method, digest)
    notify("note", f"Saved as run #{run_id}")
    return Outcome(filename, read, extraction, decision, run_id)


def process_invoice(source, filename: str, conn, ref: storage.Reference,
                    on_stage: Callable[[str, object], None] | None = None) -> Outcome:
    """Run one invoice (one bill per file) through every stage."""
    notify = on_stage or (lambda *_: None)
    data = _bytes_of(source)
    digest = hashlib.sha256(data).hexdigest()
    read = reader.read_pdf(io.BytesIO(data))
    notify("read", read)
    return _run_stages(read, read.text, filename, digest, data, conn, ref, notify, allow_vision=True)


def process_document(source, filename: str, conn, ref: storage.Reference,
                     on_stage: Callable[[str, object], None] | None = None) -> list[Outcome]:
    """Like process_invoice, but a file holding several invoices is split and each bill is processed alone."""
    notify = on_stage or (lambda *_: None)
    data = _bytes_of(source)
    digest = hashlib.sha256(data).hexdigest()
    read = reader.read_pdf(io.BytesIO(data))
    notify("read", read)
    segments = splitter.split_invoices(read.text) if read.text else [read.text]
    if len(segments) <= 1:
        return [_run_stages(read, read.text, filename, digest, data, conn, ref, notify, allow_vision=True)]

    notify("note", f"This file holds {len(segments)} invoices - splitting them into separate bills")
    outcomes = []
    for number, segment in enumerate(segments, start=1):
        notify("note", f"--- bill {number} of {len(segments)} ---")
        part_read = reader.ReadResult(segment, read.mode, read.error, read.pages, read.confidence, read.warnings)
        outcomes.append(_run_stages(part_read, segment, f"{filename} (bill {number})", f"{digest}#{number}",
                                    None, conn, ref, notify, allow_vision=False))
    return outcomes
