#!/usr/bin/env python3
"""
Simple CSV column remover.

Usage:
  python remove_columns.py --input dataset.csv --output dataset_clean.csv
  python remove_columns.py --inplace --backup

This will remove the columns: llm_score_1_to_5, verdict, strengths, gaps if they exist.
"""
import argparse
import csv
import shutil
from pathlib import Path

DEFAULT_COLS = ["llm_score_1_to_5", "verdict", "strengths", "gaps"]


def remove_columns(input_path: Path, output_path: Path, cols_to_remove, inplace=False, backup=False):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # If inplace and backup requested, make backup
    if inplace and backup:
        bak = input_path.with_suffix(input_path.suffix + ".bak")
        shutil.copy2(input_path, bak)
        print(f"Backup written to: {bak}")

    # Read input CSV
    with input_path.open("r", newline='', encoding='utf-8') as f_in:
        reader = csv.DictReader(f_in)
        # Determine remaining fieldnames
        fieldnames = [fn for fn in reader.fieldnames if fn not in cols_to_remove]

        # If no change, just copy or write
        if not fieldnames:
            raise RuntimeError("No columns remain after removing requested columns.")

        # Write to temporary output then move
        tmp_output = output_path.with_suffix(output_path.suffix + ".tmp")
        with tmp_output.open("w", newline='', encoding='utf-8') as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                out_row = {k: v for k, v in row.items() if k in fieldnames}
                writer.writerow(out_row)

    # Move temp to final
    shutil.move(str(tmp_output), str(output_path))
    print(f"Wrote cleaned CSV to: {output_path}")


def main():
    p = argparse.ArgumentParser(description="Remove specific columns from a CSV file")
    p.add_argument("--input", "-i", type=str, default="dataset.csv", help="Input CSV file path")
    p.add_argument("--output", "-o", type=str, default="dataset_clean.csv", help="Output CSV file path")
    p.add_argument("--cols", "-c", type=str, nargs='*', default=DEFAULT_COLS, help="Columns to remove")
    p.add_argument("--inplace", action="store_true", help="Overwrite the input file (will write to output then replace input)")
    p.add_argument("--backup", action="store_true", help="When used with --inplace, create a .bak copy of the original input")
    args = p.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if args.inplace:
        # write to output first then replace input
        remove_columns(input_path, output_path, set(args.cols), inplace=True, backup=args.backup)
        # replace
        shutil.move(str(output_path), str(input_path))
        print(f"Replaced {input_path} with cleaned CSV")
    else:
        remove_columns(input_path, output_path, set(args.cols), inplace=False, backup=False)


if __name__ == '__main__':
    main()
