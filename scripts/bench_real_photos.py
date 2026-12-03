"""Real-photo retrieval accuracy against the full gallery.

    python scripts/bench_real_photos.py

Reads data/captures/labeling/labels.csv -- human-confirmed ground truth
produced via scripts/label_real_photos.py (edit true_id where the model's
proposal was wrong; DELETE rows that are not real cards, e.g. phantom crops).

Reports top-1/top-5 over the 20k-card gallery, plus the score/margin split
between correct and wrong answers -- the same statistics the acceptance
thresholds in apps/live.py are built on, now on a wider evidence base.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2                                          # noqa: E402
from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch                # noqa: E402
from cardreader.recognize.client import RemoteRecognizer  # noqa: E402

LABELS = config.CAPTURES_DIR / "labeling" / "labels.csv"


def find_crop(name: str):
    for base in (config.CAPTURES_DIR, config.CAPTURES_DIR / "web_scans"):
        if (base / name).exists():
            return base / name
    return None


def main() -> int:
    rows = [r for r in csv.DictReader(LABELS.open(encoding="utf-8"))
            if r.get("true_id", "").strip()]
    if not rows:
        print(f"No labeled rows in {LABELS}")
        return 1

    rec = RemoteRecognizer(fetch.load_catalog())
    if not rec.connect():
        print("recognition service unreachable")
        return 1

    top1 = top5 = 0
    correct_stats, wrong_stats = [], []
    distinct = set()

    for row in rows:
        path = find_crop(row["file"])
        if path is None:
            print(f"  missing file, skipped: {row['file']}")
            continue
        results = rec.identify(cv2.imread(str(path)), top_k=5)
        if not results:
            wrong_stats.append((0.0, 0.0))
            continue
        ids = [m.card["id"] for m in results]
        truth = row["true_id"].strip()
        distinct.add(truth)
        margin = (results[0].score / results[1].score
                  if len(results) > 1 and results[1].score > 0 else 0.0)
        if ids[0] == truth:
            top1 += 1
            correct_stats.append((results[0].score, margin))
        else:
            wrong_stats.append((results[0].score, margin))
            print(f"  MISS {row['file']}: truth {truth}, "
                  f"got {ids[0]} ({results[0].card['name']}) at {results[0].score:.3f}")
        if truth in ids:
            top5 += 1

    n = len(correct_stats) + len(wrong_stats)
    print(f"\n{n} real photos / {len(distinct)} distinct cards, "
          f"gallery {len(rec.by_id):,}")
    print(f"top-1: {top1}/{n} = {top1 / n:.1%}")
    print(f"top-5: {top5}/{n} = {top5 / n:.1%}")

    def stats(label, data):
        if not data:
            return
        scores = sorted(s for s, _ in data)
        margins = sorted(m for _, m in data)
        mid = len(data) // 2
        print(f"{label}: n={len(data)}  median score {scores[mid]:.3f}  "
              f"median margin {margins[mid]:.2f}x")

    stats("correct", correct_stats)
    stats("wrong  ", wrong_stats)
    rec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
