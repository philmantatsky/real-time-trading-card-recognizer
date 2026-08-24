"""Score the pHash baseline on a generated training set's query/reference split.

This is the apples-to-apples number the TAO model must beat. The earlier
`benchmark_baseline.py` figures came from its own on-the-fly degradation; this
one runs on the *exact* files the model will be trained and evaluated on.

Two galleries are scored, and the difference between them matters:

* **dataset gallery** - only the classes in this training set (e.g. 2,000).
  This is what TAO's ml_recog evaluation reports, so it is the number to compare
  a trained model against.
* **full catalog index** - all 20,426 cards. This is deployment reality: far more
  distractors, so accuracy is strictly lower. Quoting only the small-gallery
  number would flatter the system.

    python scripts/eval_baseline_on_dataset.py --dataset /home/phill/card-training
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                            # noqa: E402
from cardreader.match.phash import PHashIndex, signature  # noqa: E402


def _imread(path: Path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _to_card_canvas(img: np.ndarray) -> np.ndarray:
    """Undo the square training resize back to card geometry.

    The catalog index was hashed from 440x614 art, while training samples are
    squashed to 224x224. Comparing the two directly would measure that aspect
    mismatch as much as recognition, so restore the canvas first.
    """
    return cv2.resize(img, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_CUBIC)


def evaluate(index: PHashIndex, queries, label: str, restore: bool, top_k: int = 5):
    top1 = top5 = 0
    dist_right, dist_wrong, latencies = [], [], []

    for card_id, path in queries:
        img = _imread(path)
        if img is None:
            continue
        if restore:
            img = _to_card_canvas(img)

        t0 = time.perf_counter()
        results = index.query(img, top_k=top_k)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ids = [r.card["id"] for r in results]
        if ids and ids[0] == card_id:
            top1 += 1
            dist_right.append(results[0].distance)
        elif ids:
            dist_wrong.append(results[0].distance)
        if card_id in ids:
            top5 += 1

    n = len(queries)
    print(f"\n--- {label} ({len(index):,} cards in gallery) ---")
    print(f"  queries         {n:,}")
    print(f"  top-1           {top1:,}/{n:,}  ({100.0 * top1 / n:.1f}%)")
    print(f"  top-5           {top5:,}/{n:,}  ({100.0 * top5 / n:.1f}%)")
    if dist_right:
        print(f"  dist if right   median {int(np.median(dist_right))}")
    if dist_wrong:
        print(f"  dist if wrong   median {int(np.median(dist_wrong))}")
    if latencies:
        print(f"  latency         {np.mean(latencies):.2f} ms mean")
    return {"top1": top1 / n, "top5": top5 / n, "n": n, "gallery": len(index)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--limit", type=int, default=0,
                        help="cap the number of query images (0 = all)")
    parser.add_argument("--skip-full", action="store_true",
                        help="skip the 20k-card catalog comparison")
    args = parser.parse_args()

    root = Path(args.dataset)
    ref_dir, query_dir = root / "reference", root / "query"
    if not ref_dir.is_dir() or not query_dir.is_dir():
        print(f"Expected reference/ and query/ under {root}")
        return 1

    # ---- build the gallery from the dataset's own reference images ----------
    print("Hashing dataset gallery ...")
    rows, cards = [], []
    for class_dir in sorted(ref_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.glob("*.jpg")):
            img = _imread(img_path)
            if img is None:
                continue
            rows.append(signature(_to_card_canvas(img)))
            cards.append({"id": class_dir.name})
            break

    dataset_index = PHashIndex(np.vstack(rows), cards)
    print(f"  {len(dataset_index):,} classes")

    queries = []
    for class_dir in sorted(query_dir.iterdir()):
        if class_dir.is_dir():
            for img_path in sorted(class_dir.glob("*.jpg")):
                queries.append((class_dir.name, img_path))
    if args.limit:
        step = max(1, len(queries) // args.limit)
        queries = queries[::step][:args.limit]
    print(f"  {len(queries):,} query images")

    results = {"dataset_gallery": evaluate(dataset_index, queries,
                                           "dataset gallery", restore=True)}

    # ---- and against the real 20k catalog ----------------------------------
    if not args.skip_full:
        try:
            from cardreader.catalog import fetch
            full = PHashIndex.load(fetch.load_catalog())
            results["full_catalog"] = evaluate(full, queries,
                                               "full catalog", restore=True)
        except FileNotFoundError as exc:
            print(f"\n(skipping full-catalog eval: {exc})")

    out = root / "baseline_eval.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")
    print("\nThe 'full catalog' row is the deployment-realistic number.")
    print("The 'dataset gallery' row is what TAO's ml_recog eval will report,")
    print("so compare a trained model against THAT one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
