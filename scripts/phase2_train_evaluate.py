"""PHASE 2 — Train, calibrate, compare baselines, and evaluate Influencer Intel.

Reads `data/processed/posts_features.parquet`, trains candidate ML models on
chronological splits, calibrates 80% split-conformal prediction intervals on
validation residuals, evaluates once on the strictly unseen chronological test
set, and writes artifacts + reports to `models/`.

Usage:
    python scripts/phase2_train_evaluate.py
    python scripts/phase2_train_evaluate.py --run-llm-baseline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.train_model import train_influencer_intel  # noqa: E402
from utils.config import FEATURES_PARQUET, MODELS_DIR  # noqa: E402


def _print_summary(report: dict) -> None:
    print(f"\n=== PHASE 2 EVALUATION SUMMARY ({report['model_version']}) ===")
    si = report["split_info"]
    print(f"Chronological rows: train={si['train_rows']} | val={si['val_rows']} | test={si['test_rows']}")

    for target in ("views", "engagement"):
        sec = report[target]
        tm = sec["test_metrics"]
        bm = sec["baseline_recent_average"]["test"]
        ic = sec["interval_coverage"]
        imp = sec["improvement_vs_recent_avg_pct"]
        print(f"\n--- Target: {target.upper()} (selected: {sec['selected_model']}) ---")
        print(f"  Test MAE        : {tm['mae']:,.2f}  (Recent-Avg baseline: {bm['mae']:,.2f} | Δ={imp['test_mae_pct']:+.2f}%)")
        print(f"  Test RMSE       : {tm['rmse']:,.2f}  (Recent-Avg baseline: {bm['rmse']:,.2f})")
        print(f"  Test RMSE log1p : {tm['rmse_log1p']:.4f}  (Recent-Avg baseline: {bm['rmse_log1p']:.4f} | Δ={imp['test_rmse_log1p_pct']:+.2f}%)")
        print(f"  Test R²         : {tm['r2']}")
        print(
            f"  80% PI coverage : {ic['empirical_coverage']*100:.1f}% "
            f"(target 80.0%, err={ic['calibration_error']*100:+.1f}%, n={ic['n_observations']})"
        )
        print("  Validation RMSE (log1p) by model:")
        for mname, metrics in sec["val_candidates"].items():
            print(f"    - {mname:<14}: {metrics['rmse_log1p']:.4f} (MAE={metrics['mae']:,.1f})")
        print("  Top 5 features:")
        for feat in sec["top_features"][:5]:
            print(f"    - {feat['feature']:<30}: {feat['importance']*100:.1f}%")

    llm_b = report["views"].get("baseline_llm")
    if llm_b:
        print(f"\n--- Baseline B (LLM Views Predictor) ---")
        print(f"  Status: {llm_b.get('status')} — {llm_b.get('reason') or llm_b.get('subset_note')}")

    print(f"\nArtifacts saved to: {MODELS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Influencer Intel ML models.")
    parser.add_argument("--features-path", type=Path, default=FEATURES_PARQUET)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--run-llm-baseline", action="store_true")
    args = parser.parse_args()

    if not args.features_path.exists():
        raise FileNotFoundError(
            f"Feature matrix not found at {args.features_path}. "
            "Run `python scripts/phase1_build_dataset.py` first."
        )

    features_df = pd.read_parquet(args.features_path)
    report = train_influencer_intel(
        features_df=features_df,
        models_dir=args.models_dir,
        run_llm_baseline=args.run_llm_baseline,
    )
    _print_summary(report)


if __name__ == "__main__":
    main()
