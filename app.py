"""AP Invoice Processor - Streamlit UI. All business logic lives in the `processor` package."""
from __future__ import annotations

import json
from html import escape

import pandas as pd
import streamlit as st

from processor import config, pipeline, storage
from processor.reader import ocr_available
from processor.rules import APPROVE, REJECT, REVIEW

st.set_page_config(page_title="AP Invoice Processor", page_icon="🧾", layout="wide")

EMOJI = {APPROVE: "&#9989;", REVIEW: "&#128064;", REJECT: "&#9940;"}
STATUS_LABEL = {"pass": "PASS", "warn": "NOTE", "fail": "FAIL"}
STAGE_TITLES = {"read": "1. Reading document", "extract": "2. Extracting fields", "validate": "3. Validating rules"}


# ----------------------------------------------------------------------------- helpers
def load_css() -> None:
    css = (config.ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def money(value) -> str:
    return "-" if value is None or pd.isna(value) else f"{value:,.2f}"


def render_header() -> None:
    st.markdown(
        "<div class='hero'><h1><span class='em'>&#129534;</span>AP Invoice Processor</h1>"
        "<p>From vendor PDF to an explained decision - every step visible and auditable.</p></div>",
        unsafe_allow_html=True)
    items = [("Extraction engine", config.engine_name()),
             ("OCR", "Available" if ocr_available() else "Not installed"),
             ("Amount tolerance", f"&plusmn;{config.TOLERANCE:.0%}"),
             ("Pipeline", "Read &rarr; Extract &rarr; Validate &rarr; Decide &rarr; Save")]
    chips = "".join(f"<div class='status-item'>{label}: <b>{value}</b></div>" for label, value in items)
    st.markdown(f"<div class='status-row'>{chips}</div>", unsafe_allow_html=True)


def render_decision(result) -> None:
    questions = "".join(f"<li>{escape(q)}</li>" for q in dict.fromkeys(result.questions))
    open_questions = f"<p><b>Open questions</b></p><ul>{questions}</ul>" if questions else ""
    st.markdown(
        f"<div class='card {result.decision}'><h2>{EMOJI[result.decision]} {result.decision}</h2>"
        f"<p><b>Reason:</b> {escape(result.reason)}</p>"
        f"<p><b>Next action:</b> {escape(result.next_action)}</p>{open_questions}</div>",
        unsafe_allow_html=True)

    summary = result.summary
    if "po_amount" in summary:
        cols = st.columns(4)
        cols[0].metric("PO amount", money(summary["po_amount"]))
        cols[1].metric("Already billed", money(summary["po_billed"]))
        cols[2].metric("Remaining", money(summary["po_remaining"]))
        cols[3].metric("Payment due", summary.get("due_date", "-"))


def show_stage(stage: str, payload) -> None:
    """Callback used by the pipeline to display each stage as it completes."""
    if stage == "note":                                  # live agent trace: one line as the agent works
        st.write(f"&#8250; {payload}")
        return
    with st.status(STAGE_TITLES[stage], expanded=True) as box:
        if stage == "read":
            st.write(f"Read mode: **{'OCR (scanned image)' if payload.mode == 'ocr' else 'Digital text'}**"
                     f" &middot; {payload.pages} page(s)")
            st.code(payload.text[:800] or "(no text found)")
        elif stage == "extract":
            st.write(f"Extraction method: **{payload.method}**")
            fields = payload.fields
            scalar = {k: v for k, v in fields.items() if k != "line_items"}
            st.dataframe(pd.DataFrame({"field": scalar.keys(), "value": [str(v) if v is not None else "-" for v in scalar.values()]}),
                         hide_index=True, width="stretch")
            if fields["line_items"]:
                st.caption("Line items")
                st.dataframe(pd.DataFrame(fields["line_items"]), hide_index=True, width="stretch")
            for warning in payload.warnings:
                st.warning(warning)
        else:
            checks = pd.DataFrame(payload.checks)
            checks["status"] = checks["status"].map(STATUS_LABEL)
            st.dataframe(checks, hide_index=True, width="stretch")
        box.update(label=f"{STAGE_TITLES[stage]} - done", state="complete")


def sample_names() -> list[str]:
    return sorted(p.name for p in config.SAMPLES_DIR.glob("*.pdf")) if config.SAMPLES_DIR.is_dir() else []


# ----------------------------------------------------------------------------- tabs
def tab_process(ref: storage.Reference) -> None:
    col_sample, col_upload = st.columns(2)
    pick = col_sample.selectbox("Sample invoice", ["-"] + sample_names())
    upload = col_upload.file_uploader("...or upload a PDF", type="pdf")

    if not st.button("Run process", type="primary"):
        return
    if not upload and pick == "-":
        st.warning("Select a sample invoice or upload a PDF first.")
        return

    source = upload if upload else config.SAMPLES_DIR / pick
    name = upload.name if upload else pick
    st.subheader("Live run")
    with storage.connect() as conn:
        outcomes = pipeline.process_document(source, name, conn, ref, on_stage=show_stage)
    for number, outcome in enumerate(outcomes, start=1):
        if len(outcomes) > 1:
            st.subheader(f"Bill {number} of {len(outcomes)}")
        render_decision(outcome.decision)
        if outcome.decision.vendor_draft:
            with st.expander(f"Draft reply to vendor ({outcome.decision.draft_engine})"):
                st.code(outcome.decision.vendor_draft, language=None)
        st.caption(f"Saved as run #{outcome.run_id} - see the Dashboard tab.")
    if any(o.decision.decision == APPROVE for o in outcomes):
        st.balloons()


def tab_batch(ref: storage.Reference) -> None:
    st.subheader("Batch run")
    st.caption("Process several invoices one after another. Each result is saved immediately, so later invoices "
               "are checked against earlier ones (duplicates, PO balances).")
    uploads = st.file_uploader("Upload multiple PDFs", type="pdf", accept_multiple_files=True, key="batch_up")
    samples = sample_names()
    use_samples = st.checkbox(f"Include all {len(samples)} sample invoices first (in order)", value=True)
    reset_first = st.checkbox("Reset history before running (clean demo)", value=False)

    if not st.button("Run batch", type="primary"):
        return
    queue = ([(n, config.SAMPLES_DIR / n) for n in samples] if use_samples else []) + [(f.name, f) for f in uploads or []]
    if not queue:
        st.warning("Nothing to run. Tick the sample option or upload PDFs.")
        return

    rows, bar, live = [], st.progress(0, text="Starting batch..."), st.empty()
    with storage.connect() as conn:
        if reset_first:
            storage.reset(conn)
        for i, (name, source) in enumerate(queue):
            bar.progress(i / len(queue), text=f"Processing {i + 1} of {len(queue)}: {name}")
            for outcome in pipeline.process_document(source, name, conn, ref):
                fields = outcome.extraction.fields
                rows.append({"#": len(rows) + 1, "file": outcome.filename, "vendor": fields["vendor"],
                             "invoice_no": fields["invoice_no"], "total": fields["total"],
                             "decision": outcome.decision.decision, "reason": outcome.decision.reason})
                live.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    bar.progress(1.0, text=f"Batch complete: {len(queue)} invoices processed")

    results = pd.DataFrame(rows)
    cols = st.columns(3)
    for col, decision in zip(cols, (APPROVE, REVIEW, REJECT)):
        col.metric(decision.title(), int((results.decision == decision).sum()))


def tab_review() -> None:
    st.subheader("Review queue")
    st.caption("Bills the rules held for a person. Claim one, add a note, then approve or reject it. "
               "Every action is kept in the audit trail, and approving or rejecting settles the bill.")
    with storage.connect() as conn:
        queue = storage.open_queue(conn)
        if queue.empty:
            st.success("Nothing is waiting for review.")
            return
        labels = {int(r.id): f"#{r.id} - {r.vendor or 'unknown vendor'} - {r.invoice_no or 'no invoice number'} - {money(r.total)}"
                  for r in queue.itertuples()}
        run_id = st.selectbox("Held bill", list(labels), format_func=labels.get)
        row = queue[queue.id == run_id].iloc[0]
        details = json.loads(row.details or "{}")

        questions = "".join(f"<li>{escape(q)}</li>" for q in dict.fromkeys(details.get("questions", [])))
        st.markdown(
            f"<div class='card REVIEW'><h2>&#128064; Held for review</h2>"
            f"<p><b>Reason:</b> {escape(row.reason or '')}</p>"
            f"{'<p><b>Open questions</b></p><ul>' + questions + '</ul>' if questions else ''}</div>",
            unsafe_allow_html=True)

        category = storage.failing_category(row.details)
        cases = storage.similar_cases(conn, row.vendor, category)
        st.markdown(f"**Earlier reviewer decisions for this vendor and exception** (`{category}`): "
                    f"{cases['approved']} approved, {cases['rejected']} rejected")
        hint = storage.pattern_suggestion(cases)
        if hint:
            st.info(hint)
        for note in cases["notes"]:
            st.caption(f"Note from an earlier decision: {note}")
        if details.get("vendor_draft"):
            with st.expander(f"Draft reply to vendor ({details.get('draft_engine', '')})"):
                st.code(details["vendor_draft"], language=None)

        render_details_tables(details)
        reviewer = st.text_input("Reviewer full name", key=f"reviewer_name_{run_id}")
        employee_code = st.text_input("Employee code", key=f"employee_code_{run_id}")
        note = st.text_input("Review remarks (required for approval or rejection)", key=f"reviewer_note_{run_id}")
        cols = st.columns(4)
        chosen = None
        if cols[0].button("Claim"):
            chosen = "claim"
        if cols[1].button("Add comment"):
            chosen = "comment"
        if cols[2].button("Approve", type="primary"):
            chosen = "approve"
        if cols[3].button("Reject"):
            chosen = "reject"
        if chosen:
            try:
                storage.record_action(conn, int(run_id), chosen, reviewer, note, employee_code=employee_code)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

        st.subheader("Audit trail for this bill")
        trail = storage.history_for_run(conn, int(run_id))
        if trail.empty:
            st.caption("No reviewer actions yet.")
        else:
            st.dataframe(trail, hide_index=True, width="stretch")


def render_details_tables(details: dict) -> None:
    """Show one run's stored details as tables: fields, line items, checks, questions and revisions."""
    fields = details.get("fields") or {}
    st.markdown("**Extracted fields**")
    st.dataframe(pd.DataFrame([{"field": k, "value": "" if v is None else str(v)}
                               for k, v in fields.items() if k != "line_items"]),
                 hide_index=True, width="stretch")
    items = fields.get("line_items") or []
    if items:
        st.markdown("**Line items**")
        st.dataframe(pd.DataFrame(items).astype(str), hide_index=True, width="stretch")
    checks = details.get("checks") or []
    if checks:
        st.markdown("**Checks**")
        st.dataframe(pd.DataFrame(checks).astype(str), hide_index=True, width="stretch")
    questions = details.get("questions") or []
    if questions:
        st.markdown("**Open questions**")
        st.dataframe(pd.DataFrame({"question": questions}), hide_index=True, width="stretch")
    revisions = details.get("revisions") or []
    if revisions:
        st.markdown("**Earlier versions of this bill**")
        st.dataframe(pd.DataFrame(revisions).astype(str), hide_index=True, width="stretch")


def render_donut(df: pd.DataFrame) -> None:
    counts, total = df.decision.value_counts(), len(df)
    parts = [(APPROVE, "Approved", "#10b981"), (REVIEW, "Needs review", "#f59e0b"), (REJECT, "Rejected", "#ef4444")]
    stops, acc = [], 0.0
    for key, _, colour in parts:
        share = counts.get(key, 0) / total * 100
        stops.append(f"{colour} {acc:.2f}% {acc + share:.2f}%")
        acc += share
    legend = "".join(
        f"<div class='lg'><span class='dot' style='background:{colour}'></span>"
        f"<span class='nm'>{label} <small>({counts.get(key, 0)})</small></span>"
        f"<span class='pc'>{counts.get(key, 0) / total:.0%}</span></div>" for key, label, colour in parts)
    st.markdown(
        f"<div class='donutwrap'><div class='donut' style='background:conic-gradient({', '.join(stops)})'>"
        f"<div class='hole'><b>{total}</b><span>Invoices</span></div></div><div class='legend'>{legend}</div></div>",
        unsafe_allow_html=True)


def render_po_tracker(ref: storage.Reference, conn) -> None:
    rows = []
    for _, po in ref.pos.iterrows():
        billed = storage.billed_for_po(conn, po.po_number)
        pending = storage.pending_for_po(conn, po.po_number)
        rows.append({"PO": po.po_number, "vendor": po.vendor, "status": po.status, "currency": po.currency,
                     "PO amount": po.amount, "billed (approved)": billed, "pending review": pending,
                     "remaining": po.amount - billed, "used %": round(billed / po.amount * 100, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def tab_dashboard(ref: storage.Reference) -> None:
    with storage.connect() as conn:
        df = storage.history(conn)
        if df.empty:
            st.info("No runs yet. Process an invoice to populate the dashboard.")
            return

        cols = st.columns(5)
        cols[0].metric("Total runs", len(df))
        for col, decision in zip(cols[1:4], (APPROVE, REVIEW, REJECT)):
            col.metric(decision.title(), int((df.decision == decision).sum()))
        cols[4].metric("Auto-approval rate", f"{(df.decision == APPROVE).mean():.0%}")

        money_cols = st.columns(3)
        for col, decision, label in zip(money_cols, (APPROVE, REVIEW, REJECT), ("Approved value", "Awaiting review", "Rejected value")):
            col.metric(label, money(df.loc[df.decision == decision, "total"].sum()))

        st.subheader("Invoice status distribution")
        render_donut(df)

        reasons = df.details.map(lambda d: json.loads(d).get("reasons", [])).explode().dropna()
        reasons = reasons[~reasons.str.startswith("All checks passed")]
        if not reasons.empty:
            st.subheader("Most common exception reasons")
            st.bar_chart(reasons.value_counts(), horizontal=True)

        st.subheader("PO utilisation")
        render_po_tracker(ref, conn)

        st.subheader("Run history")
        st.dataframe(df.drop(columns=["details"]), width="stretch", hide_index=True)
        st.download_button("Download history (CSV)", df.drop(columns=["details"]).to_csv(index=False),
                           file_name="invoice_runs.csv", mime="text/csv")
        run_id = st.selectbox("Inspect run (full audit trail)", df.id)
        render_details_tables(json.loads(df[df.id == run_id].iloc[0].details or "{}"))

        if st.button("Reset history"):
            storage.reset(conn)
            st.rerun()


# ----------------------------------------------------------------------------- main
def main() -> None:
    load_css()
    render_header()
    if not storage.reference_available():
        st.error("Reference data is missing. Run `python generate_samples.py` first.")
        st.stop()
    ref = storage.load_reference()

    process, batch, review, dashboard = st.tabs(["Process invoice", "Batch run", "Review queue", "Dashboard"])
    with process:
        tab_process(ref)
    with batch:
        tab_batch(ref)
    with review:
        tab_review()
    with dashboard:
        tab_dashboard(ref)


main()
