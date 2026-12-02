"""Decision-level evaluation: for every labelled sample, does the system give the documented decision?

Reports precision and recall for each decision (APPROVE / REVIEW / REJECT) plus the overall score.
Regex-only, no network, a fresh database per run, so results are reproducible.
"""
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from processor import config, pipeline, storage  # noqa: E402
from processor.rules import APPROVE, REJECT, REVIEW  # noqa: E402
from tests.test_pipeline import EXPECTED  # noqa: E402


def main() -> None:
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ.pop("GEMINI_API_KEY", None)
    ref = storage.load_reference()
    tp, fp, fn = Counter(), Counter(), Counter()
    correct = 0
    with tempfile.TemporaryDirectory() as tmp, storage.connect(Path(tmp) / "eval.db") as conn:
        for name, expected in EXPECTED.items():
            path = config.SAMPLES_DIR / f"{name}.pdf"
            actual = pipeline.process_invoice(path, path.name, conn, ref).decision.decision
            correct += actual == expected
            if actual == expected:
                tp[expected] += 1
            else:
                fp[actual] += 1
                fn[expected] += 1
            print(f"{name:<28} expected {expected:<8} got {actual:<8} {'ok' if actual == expected else 'MISS'}")

    print()
    print(f"{'decision':<10}{'precision':>12}{'recall':>10}")
    for d in (APPROVE, REVIEW, REJECT):
        p = tp[d] / (tp[d] + fp[d]) if tp[d] + fp[d] else float("nan")
        r = tp[d] / (tp[d] + fn[d]) if tp[d] + fn[d] else float("nan")
        print(f"{d:<10}{p:>12.0%}{r:>10.0%}")
    print(f"\nOverall decision accuracy: {correct}/{len(EXPECTED)} ({correct / len(EXPECTED):.0%})")
    print(f"Wrongly auto-approved (expected REVIEW or REJECT, got APPROVE): {fp[APPROVE]}")


if __name__ == "__main__":
    main()
