"""End-to-end MLOps pipeline entrypoint: data prep -> statistical EDA -> MLflow training + gate."""
from __future__ import annotations

import argparse
import json
import sys

from .data_prep import run_data_prep
from .eda import run_eda
from .train_and_gate import run_train_and_gate


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Crop Recommendation MLOps pipeline.")
    parser.add_argument("--params", type=str, default=None, help="Optional path to params.yaml.")
    args = parser.parse_args()

    prep_summary = run_data_prep(params_path=args.params)
    eda_summary = run_eda(params_path=args.params)
    passed, gate_report = run_train_and_gate(params_path=args.params, register_model=True)

    print("=== PIPELINE SUMMARY ===")
    print(json.dumps({
        "split": prep_summary,
        "eda_pca_2d_var": eda_summary["pca_2d_cumulative_variance"],
        "winner": gate_report["winner_candidate"],
        "gate_passed": passed,
        "failures": gate_report["failures"],
    }, indent=2))
    if not passed:
        print("QUALITY GATE FAILED: exiting with code 1.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
