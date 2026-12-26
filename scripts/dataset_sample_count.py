#!/usr/bin/env python3
"""
Count samples per dataset — matching the convention used by modeling.py.

Key convention (from data_preprocess.py):
  • Train split  →  ``{dataset}/test/good/img`` + ``{dataset}/test/Ungood/img``
  • Test split   →  ``{dataset}/valid/good/img`` + ``{dataset}/valid/Ungood/img``

Prints per-dataset tables with class breakdown and saves a CSV.
"""

import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_CSV = BASE_DIR / "outputs" / "dataset_sample_counts.csv"


def class_breakdown(good: int, ungood: int) -> str:
    """Return a compact class-distribution string, e.g. '63.4% / 36.6%'."""
    total = good + ungood
    if total == 0:
        return "—"
    g_pct = good / total * 100
    u_pct = ungood / total * 100
    return f"{g_pct:.1f}% / {u_pct:.1f}%"


def count_images_in_dir(d: Path) -> int:
    """Count .png/.jpg/.jpeg files in a directory (non-recursive)."""
    if not d.exists():
        return 0
    return len([f for f in d.iterdir()
                if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg")])


def main():
    datasets = sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )

    header = ["dataset", "pipeline_role", "source_dir", "good", "ungood",
              "total", "class_ratio_goog_ungood"]
    rows = []

    print(f"\n{'=':>90}")
    print(f"  DATASET SAMPLE COUNTS — matching modeling.py convention")
    print(f"{'=':>90}")
    print(f"  {'Dataset':<24s} {'Role':<8s} {'Good':>7s} {'Ungood':>7s} "
          f"{'Total':>7s}  {'Ratio (good / ungood)':>20s}")
    print(f"  {'─' * 24} {'─' * 8} {'─' * 7} {'─' * 7} {'─' * 7}  {'─' * 20}")

    grand_total = 0

    for ds in datasets:
        dataset_total = 0

        # ---- Train split (source = test/) ----
        train_good_dir = DATA_DIR / ds / "test" / "good" / "img"
        train_ungood_dir = DATA_DIR / ds / "test" / "Ungood" / "img"
        train_good = count_images_in_dir(train_good_dir)
        train_ungood = count_images_in_dir(train_ungood_dir)
        train_total = train_good + train_ungood

        # ---- Test split (source = valid/) ----
        test_good_dir = DATA_DIR / ds / "valid" / "good" / "img"
        test_ungood_dir = DATA_DIR / ds / "valid" / "Ungood" / "img"
        test_good = count_images_in_dir(test_good_dir)
        test_ungood = count_images_in_dir(test_ungood_dir)
        test_total = test_good + test_ungood

        dataset_total = train_total + test_total

        # Print rows
        if train_total > 0:
            print(f"  {ds:<24s} {'TRAIN':<8s} {train_good:>7d} {train_ungood:>7d} "
                  f"{train_total:>7d}  {class_breakdown(train_good, train_ungood):>20s}")
        if test_total > 0:
            print(f"  {ds:<24s} {'TEST':<8s} {test_good:>7d} {test_ungood:>7d} "
                  f"{test_total:>7d}  {class_breakdown(test_good, test_ungood):>20s}")

        if dataset_total == 0:
            print(f"  {ds:<24s} {'—':<8s} {'':>7s} {'':>7s} {0:>7d}")
            print()
            continue

        print(f"  {'─' * 24} {'─' * 8} {'─' * 7} {'─' * 7} {'─' * 7}  {'─' * 20}")
        print(f"  {ds:<24s} {'TOTAL':<8s} {'':>7s} {'':>7s} "
              f"{dataset_total:>7d}  {class_breakdown(train_good + test_good, train_ungood + test_ungood):>20s}")
        print()

        grand_total += dataset_total

        # CSV rows
        if train_total > 0:
            rows.append([ds, "TRAIN", "test/", train_good, train_ungood,
                         train_total, class_breakdown(train_good, train_ungood)])
        if test_total > 0:
            rows.append([ds, "TEST", "valid/", test_good, test_ungood,
                         test_total, class_breakdown(test_good, test_ungood)])

    print(f"  {'GRAND TOTAL':<24s} {'':<8s} {'':>7s} {'':>7s} "
          f"{grand_total:>7d}")
    print(f"{'=':>90}\n")

    # Save CSV
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"✔ CSV saved → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()