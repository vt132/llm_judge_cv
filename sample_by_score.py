"""Sample up to N rows per score bucket (1-5) from an evaluation CSV and write to a new CSV.

Default expected score column: llm_score_1_to_5 (can be overridden).
If the column contains floats (e.g. 4.0) they are coerced to int bucket via int(round(value)).

Usage:
  python sample_by_score.py --input eval_results.csv --output eval_sample.csv --per-bucket 200

Options:
  --score-column        Column name with numeric scores (default: llm_score_1_to_5)
  --per-bucket          Target maximum rows per bucket (default: 200)
  --buckets             Comma list of bucket values to include (default: 1,2,3,4,5)
  --seed                Random seed for reproducibility (default: 42)
  --shuffle             Shuffle rows within each bucket before taking the first N (default: enabled). Use --no-shuffle to disable.
  --preserve-order      Attempt to preserve original ordering after sampling (overrides shuffle) by sorting sampled rows by their original row index.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import List, Dict, Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample up to N rows per score bucket from a CSV")
    p.add_argument("--input", "-i", required=True, help="Input CSV path")
    p.add_argument("--output", "-o", default="sampled_by_score.csv", help="Output CSV path")
    p.add_argument("--score-column", default="llm_score_1_to_5", help="Score column name (default: llm_score_1_to_5)")
    p.add_argument("--per-bucket", type=int, default=200, help="Max rows per bucket (default: 200)")
    p.add_argument("--buckets", default="1,2,3,4,5", help="Comma-separated list of integer bucket values (default: 1,2,3,4,5)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    shuffle_group = p.add_mutually_exclusive_group()
    shuffle_group.add_argument("--shuffle", dest="shuffle", action="store_true", help="Shuffle within bucket before sampling (default)")
    shuffle_group.add_argument("--no-shuffle", dest="shuffle", action="store_false", help="Disable shuffling; take first N rows per bucket in original order")
    p.set_defaults(shuffle=True)
    p.add_argument("--preserve-order", action="store_true", help="After sampling, sort rows by original index to mimic original ordering")
    p.add_argument("--stats-json", help="Optional path to write sampling stats as JSON")
    return p.parse_args()


def coerce_bucket(value: str) -> int:
    if value is None:
        raise ValueError("Score value is None")
    v = value.strip()
    if v == "":
        raise ValueError("Empty score value")
    try:
        # Accept int-like or float-like
        f = float(v)
        # Round to nearest int (consistent with 4.0 -> 4, 2.7 -> 3 maybe? Use round())
        return int(round(f))
    except ValueError as e:
        raise ValueError(f"Cannot parse score '{value}'") from e


def main():
    args = parse_args()
    random.seed(args.seed)

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Input CSV not found: {in_path}")

    target_buckets = [int(b.strip()) for b in args.buckets.split(",") if b.strip()]

    with in_path.open("r", encoding="utf-8", newline="") as f_in:
        reader = csv.DictReader(f_in)
        rows: List[Dict[str, Any]] = list(reader)

    # Partition rows by bucket
    bucket_map: Dict[int, List[Dict[str, Any]]] = {b: [] for b in target_buckets}
    skipped_no_score = 0
    skipped_not_in_buckets = 0

    for idx, row in enumerate(rows):
        score_raw = row.get(args.score_column)
        try:
            bucket = coerce_bucket(score_raw)
        except Exception:
            skipped_no_score += 1
            continue
        if bucket not in bucket_map:
            skipped_not_in_buckets += 1
            continue
        # Attach original order index for later stable ordering if needed
        row["__orig_index"] = idx
        bucket_map[bucket].append(row)

    sampled_rows: List[Dict[str, Any]] = []
    stats = {
        "input_rows": len(rows),
        "buckets_requested": target_buckets,
        "per_bucket_limit": args.per_bucket,
        "skipped_no_score": skipped_no_score,
        "skipped_not_in_buckets": skipped_not_in_buckets,
        "bucket_counts": {},
        "bucket_sampled_counts": {},
    }

    for b in target_buckets:
        bucket_rows = bucket_map.get(b, [])
        stats["bucket_counts"][b] = len(bucket_rows)
        if args.shuffle and not args.preserve_order:
            random.shuffle(bucket_rows)
        take = min(args.per_bucket, len(bucket_rows))
        chosen = bucket_rows[:take]
        stats["bucket_sampled_counts"][b] = len(chosen)
        sampled_rows.extend(chosen)

    # Final ordering
    if args.preserve_order:
        sampled_rows.sort(key=lambda r: r.get("__orig_index", 0))
    else:
        # Keep concatenation order (buckets in given order)
        pass

    # Remove helper key
    for r in sampled_rows:
        r.pop("__orig_index", None)

    # Write output
    out_path = Path(args.output)
    if sampled_rows:
        fieldnames = list(sampled_rows[0].keys())
    else:
        # Fallback to original headers if no rows sampled
        fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampled_rows)

    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Sampled {len(sampled_rows)} rows -> {out_path}")
    print("Stats:")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
