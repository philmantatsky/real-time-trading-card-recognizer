"""Generate the training set for the TAO metric-learning embedding model.

Layout follows TAO's `ml_recog` (Metric Learning Recognition) convention, which
is ImageFolder-style with one directory per class:

    data/training/
      train/<card_id>/*.jpg       augmented crops
      val/<card_id>/*.jpg         held-out augmented crops
      reference/<card_id>/0.jpg   clean gallery image (what we retrieve against)
      query/<card_id>/*.jpg       augmented probes for retrieval eval

`reference` + `query` mirror deployment exactly: the gallery is clean scan art,
the probe is a camera-degraded crop.

    # prove the loop on a subset first (recommended)
    python scripts/build_training_set.py --cards 2000 --per-card 12

    # full run, all 20,426 cards
    python scripts/build_training_set.py --cards 0 --per-card 12

Start with a subset. A full 20k x 12 run is ~245k images and takes a while; there
is no point paying that cost before the training loop is known to work.
"""

import argparse
import json
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch, images        # noqa: E402
from cardreader.data import augment as aug          # noqa: E402

DEFAULT_TRAINING_DIR = config.DATA_DIR / "training"

# JPEG quality for what we write. High, because augmentation already applies its
# own (lower, randomised) compression -- we must not stack a second fixed loss on
# top and bake it into every sample.
WRITE_QUALITY = 95


def _load_card(card: Dict) -> np.ndarray:
    path = images.image_path(card, "small")
    buf = np.fromfile(str(path), dtype=np.uint8)
    art = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if art is None:
        raise ValueError(f"unreadable art: {path}")
    # Reference art is flat-scanned, so it only needs putting on the same canvas
    # the detector's rectified output uses.
    return cv2.resize(art, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_AREA)


def _write(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, WRITE_QUALITY])
    if not ok:
        raise RuntimeError(f"encode failed for {path}")
    buf.tofile(str(path))


def _build_one(args: Tuple[Dict, int, int, int, str, int, str]) -> Tuple[str, int, str]:
    """Generate every split for a single card. Runs in a worker process."""
    card, n_train, n_val, n_query, severity, seed, out_dir = args
    out = Path(out_dir)
    card_id = card["id"]

    try:
        art = _load_card(card)
    except Exception as exc:  # noqa: BLE001 - reported, does not kill the batch
        return card_id, 0, f"{type(exc).__name__}"

    # Seed per card so a re-run reproduces the same dataset.
    rng = np.random.default_rng(seed)
    written = 0

    # Gallery: clean, no augmentation -- but the SAME preprocessing.
    _write(out / "reference" / card_id / "0.jpg", aug.preprocess(art))
    written += 1

    for split, count in (("train", n_train), ("val", n_val), ("query", n_query)):
        for i in range(count):
            sample = aug.make_sample(art, rng, severity)
            _write(out / split / card_id / f"{i}.jpg", sample)
            written += 1

    return card_id, written, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cards", type=int, default=2000,
                        help="how many cards to include; 0 means all")
    parser.add_argument("--per-card", type=int, default=12,
                        help="training crops per card")
    parser.add_argument("--val-per-card", type=int, default=3)
    parser.add_argument("--query-per-card", type=int, default=3)
    parser.add_argument("--severity", choices=tuple(aug.SEVERITY), default="medium")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--clean", action="store_true",
                        help="delete any existing training set first")
    parser.add_argument(
        "--out", type=str, default=str(DEFAULT_TRAINING_DIR),
        help="output directory. STRONGLY prefer a path inside the WSL filesystem "
             "(e.g. /root/card-training): the project lives under OneDrive, which "
             "would try to sync every generated file, and TAO reading training data "
             "from /mnt/c goes over the slow 9p mount.")
    args = parser.parse_args()

    TRAINING_DIR = Path(args.out)

    cards = fetch.load_catalog()
    have_art = [c for c in cards if images.image_path(c, "small").exists()]
    print(f"Catalog: {len(cards)} cards, {len(have_art)} with reference art")

    picker = random.Random(args.seed)
    selected = have_art if args.cards <= 0 else picker.sample(
        have_art, min(args.cards, len(have_art)))

    per_card = 1 + args.per_card + args.val_per_card + args.query_per_card
    total = len(selected) * per_card
    print(f"Generating {len(selected)} classes x {per_card} images = {total:,} files")
    print(f"Severity: {args.severity}   Output: {TRAINING_DIR}")

    if args.clean and TRAINING_DIR.exists():
        print("Removing existing training set ...")
        shutil.rmtree(TRAINING_DIR)
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    jobs = [
        (card, args.per_card, args.val_per_card, args.query_per_card,
         args.severity, args.seed + i, str(TRAINING_DIR))
        for i, card in enumerate(selected)
    ]

    written = 0
    failures: List[str] = []
    started = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_build_one, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            card_id, count, status = future.result()
            written += count
            if status != "ok":
                failures.append(f"{card_id}:{status}")
            if done % 100 == 0 or done == len(jobs):
                rate = done / max(time.time() - started, 1e-6)
                eta = (len(jobs) - done) / max(rate, 1e-6)
                print(f"  {done}/{len(jobs)} classes  {written:,} images  "
                      f"{rate:.0f} cls/s  eta {eta / 60:.1f}m", end="\r", flush=True)

    elapsed = time.time() - started
    print(f"\n\nWrote {written:,} images for {len(selected) - len(failures)} classes "
          f"in {elapsed / 60:.1f}m")
    if failures:
        print(f"  {len(failures)} failed: {', '.join(failures[:5])}"
              f"{' ...' if len(failures) > 5 else ''}")

    manifest = {
        "classes": len(selected) - len(failures),
        "per_card": {"train": args.per_card, "val": args.val_per_card,
                     "query": args.query_per_card, "reference": 1},
        "severity": args.severity,
        "input_size": list(aug.INPUT_SIZE),
        "seed": args.seed,
        "images": written,
        "card_ids": [c["id"] for c in selected],
    }
    (TRAINING_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                                encoding="utf-8")
    print(f"Manifest: {TRAINING_DIR / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
