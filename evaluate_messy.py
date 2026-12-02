"""Measure how well the pipeline reads the messy scans in samples/messy against ground_truth.json.

Each file runs in its own temporary database, so one file's PO balance cannot affect another.
The engines are whatever .env enables: with no API keys this measures OCR + regex rules.

Run:  python evaluate_messy.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from processor import config, extractor, pipeline, storage  # noqa: E402

FIELDS = ("vendor", "invoice_no", "date", "po", "currency", "total")
MESSY_DIR = config.SAMPLES_DIR / "messy"


def matches(field: str, expected, actual) -> bool:
    if actual is None:
        return False
    if field == "total":
        return abs(float(actual) - float(expected)) < 0.005
    if field == "vendor":
        return extractor.ocr_key(str(expected)) == extractor.ocr_key(str(actual))
    return extractor.norm_key(str(expected)) == extractor.norm_key(str(actual))


def main() -> None:
    truth = json.loads((MESSY_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    ref = storage.load_reference()
    field_hits, field_total = Counter(), Counter()
    rows = []

    print(f"Engine: {config.engine_name()}   Files: {len(truth)}\n")
    with tempfile.TemporaryDirectory() as tmp:
        for name, expected in truth.items():
            conn = storage.connect(Path(tmp) / f"{name}.db")
            outcome = pipeline.process_invoice(MESSY_DIR / name, name, conn, ref)
            conn.close()

            fields = outcome.extraction.fields
            hits = []
            for field in FIELDS:
                ok = matches(field, expected[field], fields.get(field))
                field_total[field] += 1
                field_hits[field] += ok
                hits.append(ok)
            rows.append({
                "file": name,
                "read": outcome.read.mode + (f" {outcome.read.confidence:.0f}%" if outcome.read.confidence is not None else ""),
                "fields": f"{sum(hits)}/{len(FIELDS)}",
                "decision": outcome.decision.decision,
                "correct_fields": hits,
                "reasoning": outcome.decision.reasoning_engine,
            })

    header = f"{'file':<26}{'read':<12}{'fields':<8}{'decision':<10}{'reasoning engine'}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['file']:<26}{row['read']:<12}{row['fields']:<8}{row['decision']:<10}{row['reasoning']}")

    total_hits = sum(field_hits.values())
    total_cells = sum(field_total.values())
    print(f"\nField accuracy: {total_hits}/{total_cells} ({total_hits / total_cells:.0%})")
    print("By field:  " + "  ".join(f"{f} {field_hits[f]}/{field_total[f]}" for f in FIELDS))
    decisions = Counter(row["decision"] for row in rows)
    print("Decisions: " + ", ".join(f"{k} {v}" for k, v in decisions.most_common()))
    print("Auto-approved without a person: " + str(decisions.get("APPROVE", 0)))


if __name__ == "__main__":
    main()
