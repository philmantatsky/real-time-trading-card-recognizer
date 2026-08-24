"""Embed every catalog card with the INT8 engine to build the deployment gallery.

The 2,000-card training set was for *learning*. This builds the real index: all
20,426 cards, so the live app can identify anything in the catalog.

Adding a new set later means re-running this -- no retraining, which is the whole
reason for the retrieval architecture.

Runs inside the TAO container.

    python scripts/build_gallery_trt.py --engine /results/trt/card_embedder_int8.engine
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from build_trt_engines import PIXEL_MEAN, PIXEL_STD, INPUT_SIZE
from eval_trt_engines import Embedder

# Card canvas used when the training set was generated. Reference art goes
# through 440x614 before reaching 224x224, and the gallery must reproduce that
# exact resize chain -- otherwise gallery and query embeddings come from subtly
# different pipelines and retrieval degrades for no visible reason.
CARD_W, CARD_H = 440, 614


def preprocess_card_art(path: str) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.resize(img, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - PIXEL_MEAN) / PIXEL_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="/results/trt/card_embedder_int8.engine")
    parser.add_argument("--images", default="/cards/small",
                        help="root of data/images/small (<set_id>/<card_id>.png)")
    parser.add_argument("--out", default="/results/gallery")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.images, "*", "*.png")))
    print(f"found {len(paths):,} card images")
    if not paths:
        print("no images -- check the mount")
        return 1

    embedder = Embedder(args.engine)
    print(f"engine: {os.path.basename(args.engine)}  dim={embedder.out_shape[-1]}")

    vecs, card_ids, skipped = [], [], 0
    started = time.time()

    for i, path in enumerate(paths):
        chw = preprocess_card_art(path)
        if chw is None:
            skipped += 1
            continue
        vecs.append(embedder.embed(chw))
        # filename is "<card_id>.png"
        card_ids.append(os.path.splitext(os.path.basename(path))[0])

        if (i + 1) % 2000 == 0:
            rate = (i + 1) / (time.time() - started)
            eta = (len(paths) - i - 1) / max(rate, 1e-6)
            print(f"  {i + 1:,}/{len(paths):,}  {rate:.0f}/s  eta {eta / 60:.1f}m",
                  flush=True)

    arr = np.vstack(vecs).astype(np.float32)
    arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)

    np.savez_compressed(
        os.path.join(args.out, "gallery_int8.npz"),
        embeddings=arr,
        card_ids=np.array(card_ids, dtype=object),
    )
    meta = {
        "cards": len(card_ids),
        "dim": int(arr.shape[1]),
        "engine": os.path.basename(args.engine),
        "skipped": skipped,
        "seconds": round(time.time() - started, 1),
    }
    with open(os.path.join(args.out, "gallery_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\nembedded {len(card_ids):,} cards ({skipped} unreadable) "
          f"in {meta['seconds'] / 60:.1f}m")
    print(f"gallery: {arr.shape} -> {args.out}/gallery_int8.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
