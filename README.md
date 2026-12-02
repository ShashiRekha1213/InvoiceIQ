# AP Invoice Processor

Vendor invoice PDF in, **explained decision out** (Approve / Review / Reject), with every step visible.

## Design principles

- **AI reads, rules decide.** An LLM (Gemini) extracts fields and, for Review and Reject items, writes the explanation. Approval is made only by deterministic, auditable rules, and the LLM can never change an outcome.
- **Approvals are automatic.** When every rule passes, the invoice is approved with no human in the loop. Anything else goes to a clerk with a written reason and specific questions.
- **Never guess.** Unreadable, missing or unverifiable values are not filled in from a guess. The invoice goes to a person with the exact question to ask.
- **Stateful.** History drives duplicate detection and the remaining balance of each PO (split invoices).

## Project layout

```
app.py                  Streamlit UI only (unchanged by the hardening work)
assets/styles.css       All CSS, loaded by app.py
processor/
  config.py             Paths, thresholds, API keys (from .env)
  reader.py             Stage 1: PDF text; OCR with deskew, cleaning and orientation retry
  extractor.py          Stage 2: Gemini + regex, strict parsing, cross-checks
  rules.py              Stages 3-4: validation rules and the decision
  reasoner.py           LLM explanation for Review / Reject, with a grounding guard
  storage.py            SQLite history and reference data
  pipeline.py           read -> extract -> decide -> explain -> save
data/                   vendors.csv, pos.csv (mock procurement system)
samples/                19 generated invoices (the demo dropdown)
samples/messy/          5 degraded scans + ground_truth.json (blur, phone photo, fax, stamp)
tests/                  End-to-end tests for every sample, plus unit tests for the new logic
generate_samples.py     Rebuilds data/, samples/ and samples/messy/
evaluate_messy.py       Scores the messy scans field by field against ground truth
```

## Setup

```powershell
py -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env        # then add GEMINI_API_KEY
python generate_samples.py
python -m streamlit run app.py
```

API keys live **only** in `.env` (never in the UI). With no key the app still works: extraction uses the regex rules and rejected or review items get the rule-based explanation.
Scanned PDFs need [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) (set `TESSERACT_CMD` in `.env` if it is not on PATH).

Run the tests with `python -m pytest -q tests`, and the messy-scan benchmark with `python evaluate_messy.py`.

## Pipeline

1. **Read** - digital text via pdfplumber. Scanned or blurry pages are rendered at 300 dpi, straightened if tilted, cleaned (lighting flattened, contrast, de-noise, sharpen, black-and-white), and read with Tesseract. If a page is still unsure it is tried sideways (90 and 270 degrees). The reading with the most confident words wins, and its confidence is kept. Pages that cannot be read at all are reported, not silently dropped.
2. **Extract** - vendor, invoice no., date, PO, currency, subtotal, tax, total, line items. The LLM is cross-checked (see below). Line items may be negative (discounts and credits).
3. **Validate** - the rules below; each one records a pass / warn / fail check.
4. **Decide** - the worst outcome wins; reasons, next action and open questions are produced. APPROVE is automatic.
5. **Explain** - for Review and Reject only, the LLM writes a short reasoning from the recorded checks (see below).
6. **Save** - every run is stored with its full audit trail and shown on the dashboard.

## How the LLM is used, and how it is checked

| Step | What the LLM does | What stops it being trusted |
| --- | --- | --- |
| Extraction | Reads the invoice text and returns fields, plus the exact characters it read for the total and invoice number, and which fields it is unsure of. | Its values and quotes must be found in the document text. A match only after OCR correction (O read for 0) is flagged for confirmation. The regex parser runs as an independent reading, and a disagreement on the total or invoice number goes to review. A key field only the regex found is used but flagged. |
| Explanation | For Review and Reject, writes two to four sentences from the recorded checks and names the next step. | Every number in the reply must appear in the facts it was given. Otherwise the reply is discarded and the rule-based reasons are shown instead. It never changes the outcome. |

With no key, or if an engine fails, the app falls back to the next engine and finally to the rules. The engine used is shown in the run and in the audit trail.

## Rules and outcomes

| Rule | Result |
| --- | --- |
| Blocked / non-approved vendor | **Reject** |
| Same vendor + same invoice number (ignoring `-`, spaces, case) and same amount | **Reject** (duplicate) |
| Same invoice number once OCR errors are corrected (`1OO1` vs `1001`) | Review (possible duplicate) |
| Missing vendor / invoice no. / date / total | Review, asks for each missing field |
| Unknown vendor, or a near-miss name ("Acme Suplies") | Review |
| Vendor name variant ("ACME SUPPLIES LIMITED") | Pass with a note, matched to the master |
| Same invoice number but different amount | Review (corrected invoice?) |
| Same vendor, PO, amount and a close date under a *new* number | Review (possible duplicate) |
| No PO on invoice | Review; proposes the single open PO whose balance fits, never auto-approves |
| PO not found, wrong vendor, closed PO | Review |
| Currency differs from the PO | Review |
| Total exceeds remaining PO balance by more than 2% | Review (over-billing) |
| Total within tolerance of the balance, or a partial bill | Approve (remaining balance noted) |
| Line items / subtotal / tax / total do not add up, or total <= 0 | Review |
| Several different invoice numbers in one PDF | Review (split the file first) |
| Future-dated or older than 180 days | Review |
| Scan too blurry (mean word confidence under 50%) | Review, asks for a clean copy |
| Any OCR-read invoice | Review (see the OCR policy below) |
| Page that could not be read | Review |

Approved invoices also get a payment due date from the vendor's terms in `vendors.csv`.

## OCR policy and the auto-approve switch

By default every OCR-read invoice goes to a person, because a misread digit can move money. If you accept that trade-off for very clean scans, set `OCR_AUTO_APPROVE_MIN_CONFIDENCE` (0-100) in `.env`. Clean scans at or above that mean word confidence can then be approved automatically when every other rule passes. Blurry scans below 50% are never approved.

## Edge cases

Original four headline cases:

1. **Split invoicing** (`03`, `04`, `05`) - one PO billed in parts; each invoice is checked against the *remaining* balance, and the third is flagged as over-billing.
2. **Reformatted duplicate** (`02`, `14`) - `INV 1001` vs `INV-1001` is a duplicate; a lookalike under a new number is only a *possible* duplicate, and a reused number with a different amount is a correction, not a duplicate.
3. **Implied PO** (`09`) - no PO on the invoice; the process infers the likely PO from vendor and amount but still asks a human to confirm.
4. **Unreadable / incomplete input** (`06`, `08`) - missing fields or scanned data are never guessed; the output lists exactly what to ask.

Added in this version:

- **Discount line, auto-approved** (`16`) - a negative "early payment discount" line is parsed as a credit, so the invoice nets correctly and is approved without a human.
- **Blurry scan** (`17`) - heavy blur and grain. The OCR confidence drops, the reading is flagged, and the invoice goes to review.
- **Two invoices in one PDF** (`18`) - two different invoice numbers in one file are flagged for splitting before anything is paid.
- **Rotated scan** (`19`) - the page is sideways. It is detected and read in the right orientation.
- **Messy set** (`samples/messy/`) - a blurred invoice, a heavily blurred one, a tilted phone photo with a shadow, a fax, and a rubber-stamped invoice whose total is partly covered. These are kept out of the demo dropdown and are measured by `evaluate_messy.py`.

More checks: `07` blocked vendor, `10` arithmetic mismatch, `11` currency mismatch, `12` closed PO, `13` vendor name variant, `15` future-dated.

## Messy-scan results

`python evaluate_messy.py` runs each scan in a fresh database against `samples/messy/ground_truth.json`. The figures below come from the offline run (OCR and regex rules, no LLM key reachable from the build environment):

| File | Read (OCR confidence) | Fields correct | Decision |
| --- | --- | --- | --- |
| m01 blurred, medium | 92% | 6 / 6 | Review |
| m02 blurred, heavy | 86% | 3 / 6 (total unreadable, correctly withheld) | Review |
| m03 phone photo, tilted, shadowed | 83% | 6 / 6 | Review |
| m04 fax copy | 88% | 6 / 6 | Review |
| m05 rubber stamp over total | 91% | 5 / 6 (total read as 1,66) | Review |

Field accuracy 26 / 30 (87%). Before the deskew, flattening and orientation work the same set scored 20 / 30 (67%). With an API key the LLM reads the text the same way and the cross-checks apply.

Known limits: a stamp or blur that hides a digit is not recovered from text alone. Those invoices are sent to review with the question "what is the total?" rather than guessed. A vision model reading the page image would be the next step for that class of document.

## Persistent history and the review queue

Every decision is stored in `invoices.db`, so history survives restarts and page refreshes. Each bill is stored once:

- **Same file sent again** (same content hash, whatever its name) replaces its own row. A batch run is therefore repeatable: running the samples again from file 1 updates them in place.
- **Corrected or re-sent bill** (same vendor and invoice number) while the earlier copy is still **Review** replaces the held row, and its revision count goes up. The earlier decision stays in the audit trail.
- **Approve and Reject rows are never overwritten.** They are money decisions already taken. A re-send of an approved bill is rejected as a duplicate and stored as a separate row.
- **Retention.** Records not touched for `RUN_RETENTION_DAYS` (default 30) are purged automatically when the database is opened. Approved bills leave the PO balance when they are purged, so a long-lived system should keep balances in the ERP and use this store for the review queue and audit.

The Batch tab's "Reset history" box is now unticked by default, so a fresh run keeps earlier records. Tick it for a clean demo. The dashboard's reset button still clears everything.

## Demo order (run the batch tab; tick "Reset history" first for a clean demo)

| Sample | Expected |
| --- | --- |
| 01 happy path | Approve (automatic) |
| 02 duplicate resubmit | Reject |
| 03 / 04 split invoice | Approve / Approve |
| 05 overbill | Review |
| 06 missing fields | Review |
| 07 unapproved vendor | Reject |
| 08 scanned image | Review (OCR) |
| 09 no PO reference | Review (proposes PO-5004) |
| 10 math mismatch | Review |
| 11 currency mismatch | Review |
| 12 closed PO | Review |
| 13 vendor name variant | Approve |
| 14 possible duplicate | Review |
| 15 future dated | Review |
| 16 discount line | Approve (automatic) |
| 17 blurry scan | Review (OCR) |
| 18 two invoices in one PDF | Review |
| 19 rotated scan | Review (OCR) |

## Limitations and next steps

Matching is at totals level (line items are extracted and sum-checked, not matched to PO lines); only the first-listed currency is checked, with no FX conversion; no email intake or real ERP connection; tolerance is global rather than per vendor. Multi-invoice PDFs are flagged, not split. Next: vision-model reading of low-confidence pages, PO line matching, email ingestion, ERP API, per-vendor rules, an approval workflow for Review items.

## v4: four new features

1. **Vision reading of blurry pages.** When OCR is unsure (a key field missing, or mean confidence under 60%), the page image is sent to Gemini vision if a key is set. Values it fills are flagged ("read from the page image - confirm"). A disagreement with OCR is flagged, and the OCR value is kept. Vision is never used to auto-approve.
2. **Multi-invoice splitting.** A file holding several invoices is split at each `INVOICE` header. Each bill is validated, saved and decided on its own (named "file (bill n)").
3. **Live agent view.** The Process tab streams one line per step as the agent works: OCR confidence, extraction engine, cross-checks, each failed rule, the explanation engine, and the save.
4. **Vendor reply drafts.** REVIEW and REJECT bills get a draft email to the vendor asking for exactly what is missing. The LLM draft is used only if every number in it appears in the facts. Otherwise the template is used.

**Not verified live.** The sandbox could not reach the Anthropic or Gemini APIs. The vision, LLM-reasoning and LLM-draft paths are tested with stubs only (`tests/test_features.py`). Run them once with a real key before relying on them.

## v5: review queue, reviewer learning and edge cases

**Review queue (new tab).** Held bills are listed with their reasons and open questions. A reviewer claims a bill, adds notes, and approves or rejects it. Approve and reject settle the bill and update the PO balance. Every action, including comments, goes to an audit trail that survives restarts.

**Learning from reviewers.** For the same vendor and the same kind of exception, the queue shows how many earlier bills were approved or rejected. After three consistent decisions it suggests a standing rule. It never changes a rule itself, because a person still has to decide.

**Edge cases.**
- *Credit notes* are matched to the approved invoice they reverse. A credit is never auto-approved, because approving one reduces the PO's billed balance. It is rejected only if it names no known invoice, or if it is larger than the invoice it reverses.
- *Tax rate* is checked against the rate the invoice prints, e.g. "VAT (20%)".
- *Cross-vendor duplicates*: the same invoice number and amount under a different vendor name is held as a possible duplicate or impersonation.
- *Currency mismatch* shows the bill converted at an indicative rate (`data/fx_rates.csv`) and whether it fits the PO balance. It is still held, because the rates are indicative only.

**Not verified live.** The Anthropic key in `.env` is empty and the sandbox blocks Gemini calls, so the live model paths were not run. Everything above is rule-based and tested with generated PDFs (`tests/test_next.py`).

## Evaluation (what the numbers do and do not mean)

- `python evaluate_decisions.py` - decision precision and recall over the 19 labelled samples. Scores 100%, but these are the same samples the rules were written against, so this shows consistency, not generalisation.
- `python evaluate_messy.py` - field accuracy over 5 messy generated scans. 26/30 (87%). This is the closer measure of real-world OCR behaviour, and it is still a small sample.
- `pytest` - 92 tests covering extraction, rules, persistence, review queue and the feature paths.

## v7: PO capacity on approval

Approving a held bill re-checks the PO. If the approved total would take the PO past its amount (plus the amount tolerance), the approval is refused with the reason. Credits are exempt, because they reduce the balance. Several held bills on one PO are therefore checked one at a time, as each is approved.

## v9: noisy bills get both readings

A bill is treated as noisy when a key field is missing, when OCR's mean word confidence is below `VISION_BELOW_CONFIDENCE` (default 80, set in `.env`), or when a cross-check raises a warning. A noisy bill is read by OCR and by the vision model (Gemini). The two readings are merged, and any value the model supplies is flagged for confirmation.

To test the live models on your machine, set `GEMINI_API_KEY` in `.env`, then run `python evaluate_messy.py`. Those results are the first real measure of the model paths.

## v10: duplicate rule and reviewer accounts

**Duplicates.** A bill with the same vendor, PO, amount and a close date to an earlier bill is held, unless both bills list line items and the descriptions differ. Then it is recorded as a different bill. If either bill has no line items, or the items match, it is still held.

## v11: direct review and hybrid Gemini extraction

Run `streamlit run app.py`. No reviewer account setup is needed. Select a held bill, inspect its fields and checks, enter full name, employee code and remarks, then approve or reject. The audit trail stores the supplied identity; it is not authenticated. Use only in a trusted demo environment. Existing historical audit records remain intact.

Copy `.env.example` to `.env` and supply `GEMINI_API_KEY`. Gemini structures PDF text or OCR text into JSON. Regex independently extracts fields and checks discrepancies. Gemini vision reads uncertain scanned pages; discrepancies are flagged rather than silently overwritten. The deterministic business rules retain decision authority. Without a working Gemini key, regex remains available. Install Tesseract for scanned PDFs (`brew install tesseract` on macOS).
