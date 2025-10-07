"""Compute evaluation metrics for an evaluation CSV.

Replicates the metrics logic present at the end of eval_cv.py but exposes it
as a standalone reusable script.

Metrics:
  - pairs_evaluated: number of rows scanned (with any content)
  - rows_with_scores: number of rows where both ground truth and prediction are numeric
  - mae_score: mean absolute error (GT vs prediction)
  - pass_fail_accuracy: accuracy of pass/fail classification (pass if score >= threshold)
  - pass_threshold: threshold used for pass/fail mapping

Additional Outputs:
  - Optional per-row diff CSV with columns: original columns + gt_score, pred_score, abs_error, gt_pass, pred_pass, pass_match

CLI Usage:
  python metrics_eval.py --input eval_results.csv --output metrics.json \
        --gt-column score --pred-column llm_score_1_to_5 --pass-threshold 4 \
        --diff-csv metrics_diff.csv

If ground truth column is missing, metrics that require it will be omitted.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, List, Dict, Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute evaluation metrics for an eval CSV")
    p.add_argument("--input", "-i", required=True, help="Input evaluation CSV (e.g., eval_results.csv)")
    p.add_argument("--output", "-o", default="metrics.json", help="Output metrics JSON file")
    p.add_argument("--gt-column", default="score", help="Ground truth score column name (default: score)")
    p.add_argument("--pred-column", default="llm_score_1_to_5", help="Prediction score column name (default: llm_score_1_to_5)")
    p.add_argument("--pass-threshold", type=float, default=4.0, help="Threshold for pass/fail classification (default: 4.0)")
    p.add_argument("--diff-csv", help="Optional path to write per-row differences")
    p.add_argument("--pretty", action="store_true", help="Pretty-print metrics JSON")
    return p.parse_args()


def to_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    v = val.strip()
    if v == "" or v.upper() == "NA":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def compute_metrics(rows: List[Dict[str, Any]], gt_col: str, pred_col: str, threshold: float):
    gt_scores: List[float] = []
    pred_scores: List[float] = []
    pass_total = 0
    pass_correct = 0
    per_row_diffs = []

    for row in rows:
        gt = to_float(row.get(gt_col))
        pred = to_float(row.get(pred_col))
        if gt is not None and pred is not None:
            gt_scores.append(gt)
            pred_scores.append(pred)
            gt_pass = gt >= threshold
            pred_pass = pred >= threshold
            pass_total += 1
            if gt_pass == pred_pass:
                pass_correct += 1
            per_row_diffs.append({
                **row,
                "gt_score": gt,
                "pred_score": pred,
                "abs_error": abs(gt - pred),
                "gt_pass": gt_pass,
                "pred_pass": pred_pass,
                "pass_match": gt_pass == pred_pass,
            })
        else:
            # Still include row if diff CSV requested, but mark NAs
            per_row_diffs.append({
                **row,
                "gt_score": gt if gt is not None else "NA",
                "pred_score": pred if pred is not None else "NA",
                "abs_error": "NA",
                "gt_pass": "NA",
                "pred_pass": "NA",
                "pass_match": "NA",
            })

    mae = None
    if gt_scores:
        mae = sum(abs(g - p) for g, p in zip(gt_scores, pred_scores)) / len(gt_scores)
    pass_acc = None
    if pass_total:
        pass_acc = pass_correct / pass_total

    metrics = {
        "pairs_evaluated": len(rows),
        "rows_with_scores": len(gt_scores),
        "mae_score": round(mae, 4) if mae is not None else None,
        "pass_fail_accuracy": round(pass_acc, 4) if pass_acc is not None else None,
        "pass_threshold": threshold,
        "definition": {
            "mae": "Mean absolute error between ground truth 'score' column and prediction column",
            "pass_fail_accuracy": "Accuracy of pass/fail classification using threshold >= pass_threshold"
        },
        "columns": {
            "ground_truth": gt_col,
            "prediction": pred_col
        }
    }
    return metrics, per_row_diffs


def main():
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"Input CSV not found: {input_path}")

    with input_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    metrics, per_row_diffs = compute_metrics(rows, args.gt_column, args.pred_column, args.pass_threshold)

    out_path = Path(args.output)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2 if args.pretty else None), encoding="utf-8")

    if args.diff_csv:
        diff_path = Path(args.diff_csv)
        # Determine fieldnames union
        fieldnames = list(per_row_diffs[0].keys()) if per_row_diffs else []
        with diff_path.open("w", encoding="utf-8", newline="") as f_diff:
            writer = csv.DictWriter(f_diff, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_row_diffs)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Metrics written to {out_path}")
    if args.diff_csv:
        print(f"Per-row differences written to {args.diff_csv}")


if __name__ == "__main__":
    main()
