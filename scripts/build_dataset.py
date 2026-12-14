"""Build the committed synthetic multilingual dataset."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_PATH
from src.generator import build_dataset, label_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multilingual texts")
    parser.add_argument("--output", default=str(DATASET_PATH))
    parser.add_argument("--train-per-language", type=int, default=640)
    parser.add_argument("--test-per-language", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = build_dataset(
        train_per_language=args.train_per_language,
        test_per_language=args.test_per_language,
        seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} texts to {output}")
    print(f"train labels: {label_counts(rows, 'train')}")
    print(f"test labels: {label_counts(rows, 'test')}")


if __name__ == "__main__":
    main()
