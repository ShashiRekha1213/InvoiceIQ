"""Split a combined document into one segment per invoice.

A new invoice starts at a line that is just the word INVOICE (the usual header). The vendor name
printed directly above that header belongs to the same invoice, so it is kept with it.
"""
from __future__ import annotations

import re

HEADER = re.compile(r"^\s*(tax\s+)?invoice\s*$", re.I)


def split_invoices(text: str) -> list[str]:
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if HEADER.match(line)]
    if len(starts) < 2:
        return [text]
    begins = []
    for n, start in enumerate(starts):
        previous_end = starts[n - 1] if n else -1
        begins.append(start - 1 if start - 1 > previous_end and lines[start - 1].strip() else start)
    begins[0] = 0
    ends = begins[1:] + [len(lines)]
    segments = ["\n".join(lines[b:e]) for b, e in zip(begins, ends)]
    return [segment for segment in segments if segment.strip()]
