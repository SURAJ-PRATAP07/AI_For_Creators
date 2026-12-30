"""PHASE 4 — Step 2: Mandatory Test 4 — Rolling Time Machine Backtest.

Uses CSV-safe loading (`load_data_bundle`) so it runs identically locally and on
hosted Python environments. Saves `models/backtest_report.json` with 4 rolling
cutoffs and aggregate win/lift summary.

Usage:
    python scripts/phase4_backtest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.time_machine import CUTOFFS, run_time_machine, summarise_folds  # noqa: E402
from utils.config import MODELS_DIR  # noqa: E402
from utils.helpers import load_data_bundle  # noqa: E402


def main() -> None:
    unified_df, features_df, _ = load_data_bundle()
    folds = [run_time_machine(features_df, unified_df, q) for q in CUTOFFS]
    summary = summarise_folds(folds)
    report = {
        "summary": summary,
        "folds": folds,
        "note": (
            "Equal k=5 picks per strategy under identical pre-cutoff SIMULATED fees. "
            "Candidates are creators active in the window. Engagement counts reflect "
            "totals recorded at collection time (mature posts >= 30 days old)."
        ),
    }
    out_path = MODELS_DIR / "backtest_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== TEST 4: {len(folds)}-WINDOW ROLLING TIME MACHINE BACKTEST ===")
    for f in folds:
        print(f"  {f['cutoff']} -> {f['window_end']}: " + str({k: v["per_lakh"] for k, v in f["strategies"].items()}))
    print("\nSummary:", json.dumps(summary, indent=2))
    print(f"Saved backtest report to {out_path}")


if __name__ == "__main__":
    main()
