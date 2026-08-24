"""Build the perceptual-hash index over downloaded reference art.

    python scripts/build_index.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch, images        # noqa: E402
from cardreader.match.phash import PHashIndex, signature  # noqa: E402


def main() -> int:
    cards = fetch.load_catalog()
    print(f"Catalog: {len(cards)} cards")

    rows, kept, missing = [], [], 0
    start = time.time()

    for i, card in enumerate(cards):
        path = images.image_path(card, "small")
        if not path.exists():
            missing += 1
            continue

        # imdecode rather than imread: card ids and set names are ASCII, but the
        # project lives under a OneDrive path and imread is byte-path based.
        buf = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            missing += 1
            continue

        # Reference art is scanned flat, so it needs no rectification -- only a
        # resize onto the same canvas the camera path produces.
        image = cv2.resize(image, (config.CARD_W, config.CARD_H),
                           interpolation=cv2.INTER_AREA)
        rows.append(signature(image))
        kept.append(card)

        if (i + 1) % 500 == 0:
            print(f"  hashed {i + 1}/{len(cards)}", end="\r", flush=True)

    if not rows:
        print("No reference images found. Run scripts/build_catalog.py first.")
        return 1

    index = PHashIndex(np.vstack(rows), kept)
    index.save()

    print(f"\nIndexed {len(index)} cards in {time.time() - start:.1f}s "
          f"({missing} skipped for missing/unreadable art)")
    print(f"Saved to {config.PHASH_INDEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
