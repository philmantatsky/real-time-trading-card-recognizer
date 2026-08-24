"""Refresh the price snapshots inside the existing catalog. Nothing else.

    python scripts/refresh_prices.py
    python scripts/refresh_prices.py --sets swsh7,neo2   # just these sets

A full catalog rebuild re-downloads every field of every card; prices are the
only thing in it that actually goes stale. This asks the API for just
``id,tcgplayer,cardmarket`` per set (a fraction of the payload) and splices the
fresh blobs into the per-set checkpoint files in place. Card identity, images
and the recognition gallery are untouched -- nothing downstream needs
rebuilding afterwards.

Resumable the same way the catalog build is: each refreshed set is recorded in
``data/catalog/price_refresh.json`` with the run date, so re-running after a
failure on the same day skips what is already fresh. A new day starts a new
run.

Sets that exist upstream but not locally are reported and skipped: their cards
have no reference art or gallery embeddings, so the recognizer could not match
them anyway. Adding a new set is build_catalog.py's job.
"""

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                       # noqa: E402
from cardreader.catalog import fetch                # noqa: E402

STATE_PATH = config.CATALOG_DIR / "price_refresh.json"

# Only what pricing.py reads. The API's `select` cuts the transfer down to
# roughly a tenth of the full card objects.
PRICE_FIELDS = "id,tcgplayer,cardmarket"


def _load_state() -> Dict:
    today = date.today().isoformat()
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if state.get("date") == today:
            return state
    return {"date": today, "done": []}


def _save_state(state: Dict) -> None:
    STATE_PATH.write_text(json.dumps(state), encoding="utf-8")


def fetch_set_prices(session, set_id: str) -> Dict[str, Dict]:
    """id -> {tcgplayer, cardmarket} for one set."""
    prices: Dict[str, Dict] = {}
    page = 1
    while True:
        payload = fetch._get_page(session, {
            "q": f"set.id:{set_id}",
            "page": page,
            "pageSize": fetch.PAGE_SIZE,
            "select": PRICE_FIELDS,
        })
        batch = payload.get("data") or []
        if not batch:
            break
        for card in batch:
            prices[card["id"]] = {
                "tcgplayer": card.get("tcgplayer"),
                "cardmarket": card.get("cardmarket"),
            }
        total = payload.get("totalCount")
        if total is not None and len(prices) >= total:
            break
        if len(batch) < fetch.PAGE_SIZE:
            break
        page += 1
    return prices


def refresh_set(session, path: Path) -> int:
    """Splice fresh price blobs into one per-set checkpoint. Returns #updated.

    A card the API no longer returns keeps its old blob -- a stale price beats
    silently losing one. The file is rewritten atomically via _write_jsonl, so
    a crash mid-set cannot corrupt the checkpoint.
    """
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    fresh = fetch_set_prices(session, path.stem)
    updated = 0
    for row in rows:
        blob = fresh.get(row["id"])
        if blob is None:
            continue
        if (blob["tcgplayer"], blob["cardmarket"]) != (
                row.get("tcgplayer"), row.get("cardmarket")):
            row["tcgplayer"] = blob["tcgplayer"]
            row["cardmarket"] = blob["cardmarket"]
            updated += 1

    fetch._write_jsonl(path, rows)
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", default=None,
                        help="comma-separated set ids; default is every local set")
    args = parser.parse_args()

    local = sorted(config.BY_SET_DIR.glob("*.jsonl"))
    if not local:
        print(f"No per-set checkpoints in {config.BY_SET_DIR}. "
              "Run scripts/build_catalog.py first.")
        return 1

    if args.sets:
        wanted = {s.strip() for s in args.sets.split(",")}
        missing = wanted - {p.stem for p in local}
        if missing:
            print(f"Not in the local catalog (skipping): {', '.join(sorted(missing))}")
        local = [p for p in local if p.stem in wanted]

    from cardreader.net import make_session
    session = make_session(config.POKEMONTCG_API_KEY)
    if not config.POKEMONTCG_API_KEY:
        print("(no POKEMONTCG_API_KEY set - using the 1000 req/day anonymous tier)")

    state = _load_state()
    todo = [p for p in local if p.stem not in state["done"]]
    if len(todo) < len(local):
        print(f"Resuming today's run: {len(local) - len(todo)} set(s) already fresh.")

    start = time.time()
    total_updated = 0
    failed: List[str] = []

    for i, path in enumerate(todo, start=1):
        try:
            updated = refresh_set(session, path)
        except Exception as exc:  # noqa: BLE001 - one bad set must not kill the run
            failed.append(path.stem)
            print(f"  [{i:3d}/{len(todo)}] {path.stem:<12s} FAILED ({exc})")
            continue
        total_updated += updated
        state["done"].append(path.stem)
        _save_state(state)
        print(f"  [{i:3d}/{len(todo)}] {path.stem:<12s} {updated} price(s) changed",
              end="\r" if updated == 0 else "\n", flush=True)

    count = fetch.merge_sets()
    print(f"\n{total_updated} card(s) repriced across {len(todo) - len(failed)} "
          f"set(s) in {time.time() - start:.1f}s; catalog holds {count} cards.")
    if failed:
        print(f"{len(failed)} set(s) failed: {', '.join(failed)}")
        print("Re-run the same command to retry only those.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
