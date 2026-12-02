"""Indicative exchange rates from data/fx_rates.csv, used only to show what a foreign-currency bill
is worth in the PO's currency. A currency mismatch is always sent to a person, so these rates never
approve or reject anything on their own."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config


@lru_cache(maxsize=1)
def _table() -> dict[tuple[str, str], float]:
    path = config.DATA_DIR / "fx_rates.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    rates = {(str(r.base).upper(), str(r.quote).upper()): float(r.rate) for r in df.itertuples()}
    for (base, quote), rate in list(rates.items()):          # add the inverse pair if it is missing
        rates.setdefault((quote, base), 1.0 / rate)
    return rates


def convert(amount: float | None, source: str | None, target: str | None) -> float | None:
    """Amount in `target` currency, or None when there is no rate for the pair."""
    if amount is None or not source or not target:
        return None
    if source.upper() == target.upper():
        return amount
    rate = _table().get((source.upper(), target.upper()))
    return None if rate is None else round(amount * rate, 2)
