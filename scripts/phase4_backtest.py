"""Test 4: fair backtest over several past dates (predictor and selection only)."""
import json, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.time_machine import CUTOFFS, run_time_machine
from utils.config import FEATURES_PARQUET, MODELS_DIR, UNIFIED_POSTS_PARQUET

features, unified = pd.read_parquet(FEATURES_PARQUET), pd.read_parquet(UNIFIED_POSTS_PARQUET)
report = {"folds": [run_time_machine(features, unified, q) for q in CUTOFFS],
          "note": "5 picks per strategy, SIMULATED fees. Candidates are creators who posted in the window. "
                  "Engagement counts were recorded at collection, not at the cutoff."}
(MODELS_DIR / "backtest_report.json").write_text(json.dumps(report, indent=2))
for f in report["folds"]:
    print(f["cutoff"], {n: s["per_lakh"] for n, s in f["strategies"].items()})
