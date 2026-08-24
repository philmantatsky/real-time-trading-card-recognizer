"""Fetch the card catalog and reference art.

    python scripts/build_catalog.py                 # metadata + small images
    python scripts/build_catalog.py --metadata-only
    python scripts/build_catalog.py --limit 500     # quick smoke run
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch, images        # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--skip-metadata", action="store_true",
                        help="reuse the existing cards.jsonl, download art only")
    parser.add_argument("--size", choices=("small", "large"), default="small")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    config.ensure_dirs()

    if not args.skip_metadata:
        print("Fetching card metadata from pokemontcg.io ...")
        if not config.POKEMONTCG_API_KEY:
            print("  (no POKEMONTCG_API_KEY set - using the 1000 req/day anonymous tier)")

        start = time.time()

        def on_set(done, total, set_id, note):
            # Failures are worth a permanent line; routine progress is not.
            end = "\n" if "FAILED" in note else "\r"
            print(f"  [{done:3d}/{total}] {set_id:<12s} {note:<40s}", end=end, flush=True)

        count = fetch.build_catalog(progress=on_set)
        print(f"\n  wrote {count} cards to {config.CARDS_JSONL} "
              f"in {time.time() - start:.1f}s")

    cards = fetch.load_catalog()
    print(f"Catalog: {len(cards)} cards")

    if args.metadata_only:
        return 0

    print(f"Downloading '{args.size}' reference art ...")
    start = time.time()

    def on_image(done, total, stats):
        print(f"  {done}/{total}  {stats}", end="\r", flush=True)

    stats = images.download_images(
        cards, size=args.size, workers=args.workers,
        progress=on_image, limit=args.limit,
    )
    print(f"\n  done in {time.time() - start:.1f}s: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
