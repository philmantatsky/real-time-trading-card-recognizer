"""Pull the full card catalog from pokemontcg.io.

The catalog is the ground truth for retrieval: every card we can possibly
recognize must have a row here and a reference image on disk.

We keep only the fields the recognizer and the pricing UI actually need, so the
JSONL stays small enough to load fully into memory (~20k rows).
"""

import json
import time
from typing import Dict, List

from .. import config

# NOTE: `..net` (and therefore `requests`) is imported lazily inside the functions
# that actually make network calls. `load_catalog()` is a pure file read, and
# consumers like the training-set generator run in lean environments that have
# opencv/numpy but no HTTP stack. Importing requests at module scope would make
# reading a local JSONL file fail with ModuleNotFoundError.

PAGE_SIZE = 250

# Trimmed projection of the API's card object.
FIELDS = (
    "id,name,number,rarity,supertype,subtypes,artist,"
    "set,images,tcgplayer,cardmarket,nationalPokedexNumbers"
)


def _slim_card(card: Dict) -> Dict:
    """Keep the fields we need; drop the rest (attacks, rules text, legalities)."""
    card_set = card.get("set") or {}
    images = card.get("images") or {}
    return {
        "id": card["id"],
        "name": card.get("name"),
        "number": card.get("number"),
        "rarity": card.get("rarity"),
        "supertype": card.get("supertype"),
        "subtypes": card.get("subtypes") or [],
        "artist": card.get("artist"),
        "set_id": card_set.get("id"),
        "set_name": card_set.get("name"),
        "set_series": card_set.get("series"),
        "set_total": card_set.get("printedTotal") or card_set.get("total"),
        "released": card_set.get("releaseDate"),
        "image_small": images.get("small"),
        "image_large": images.get("large"),
        # Price blobs are snapshots; useful as a fallback when live pricing is
        # unavailable, and they carry the TCGplayer/Cardmarket product URLs.
        "tcgplayer": card.get("tcgplayer"),
        "cardmarket": card.get("cardmarket"),
    }


def _get_page(session, params: Dict, attempts: int = 6) -> Dict:
    """GET one page, retrying a persistent 5xx with long backoff.

    The session already retries at the urllib3 layer, but its whole budget is
    spent in well under a minute. pokemontcg.io 5xx outages routinely outlast
    that, so this adds a second, much slower retry loop on top.
    """
    delay = 5.0
    last = ""

    for attempt in range(attempts):
        try:
            resp = session.get(
                f"{config.POKEMONTCG_API}/cards", params=params, timeout=90
            )
            if resp.status_code == 200:
                return resp.json()
            last = f"HTTP {resp.status_code}"
        except Exception as exc:  # noqa: BLE001 - retried below
            last = f"{type(exc).__name__}: {exc}"

        if attempt < attempts - 1:
            time.sleep(delay)
            delay = min(delay * 2, 120.0)

    raise RuntimeError(f"giving up after {attempts} attempts ({last})")


def fetch_set_cards(session, set_id: str) -> List[Dict]:
    """All cards in one set.

    Fetching per set rather than paging the full 20k collection is what makes
    this job resumable: a failure costs one set, not the entire run, and a set
    that already has a file on disk can simply be skipped on the next attempt.
    """
    cards: List[Dict] = []
    page = 1

    while True:
        payload = _get_page(session, {
            "q": f"set.id:{set_id}",
            "page": page,
            "pageSize": PAGE_SIZE,
            "select": FIELDS,
        })
        batch = payload.get("data") or []
        if not batch:
            break

        cards.extend(_slim_card(c) for c in batch)

        total = payload.get("totalCount")
        if total is not None and len(cards) >= total:
            break
        if len(batch) < PAGE_SIZE:
            break
        page += 1

    return cards


def fetch_sets(session) -> List[Dict]:
    resp = session.get(f"{config.POKEMONTCG_API}/sets", params={"pageSize": 250}, timeout=60)
    resp.raise_for_status()
    return resp.json().get("data") or []


def _write_jsonl(path, rows: List[Dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_catalog(progress=None) -> int:
    """Fetch every set's cards, then merge into cards.jsonl.

    Resumable: each set is checkpointed to ``data/catalog/by_set/<id>.jsonl`` as
    soon as it completes, and an already-present file is skipped. Re-running
    after a failure only fetches what is still missing.

    Returns the number of cards in the merged catalog.
    """
    from ..net import make_session

    config.ensure_dirs()
    config.BY_SET_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session(config.POKEMONTCG_API_KEY)

    sets = fetch_sets(session)
    config.SETS_JSON.write_text(json.dumps(sets, indent=2), encoding="utf-8")

    failed: List[str] = []
    for i, card_set in enumerate(sets, start=1):
        set_id = card_set["id"]
        dest = config.BY_SET_DIR / f"{set_id}.jsonl"

        if dest.exists() and dest.stat().st_size > 0:
            if progress:
                progress(i, len(sets), set_id, "cached")
            continue

        try:
            cards = fetch_set_cards(session, set_id)
        except Exception as exc:  # noqa: BLE001 - one bad set must not kill the run
            failed.append(set_id)
            if progress:
                progress(i, len(sets), set_id, f"FAILED ({exc})")
            continue

        _write_jsonl(dest, cards)
        if progress:
            progress(i, len(sets), set_id, f"{len(cards)} cards")

    merged = merge_sets()
    if failed:
        print(f"\n  {len(failed)} set(s) failed: {', '.join(failed)}")
        print("  Re-run the same command to retry only those.")
    return merged


def merge_sets() -> int:
    """Concatenate the per-set checkpoints into cards.jsonl. Returns the count."""
    rows: List[Dict] = []
    seen = set()

    for path in sorted(config.BY_SET_DIR.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                card = json.loads(line)
                # Guard against a set being fetched twice under different ids.
                if card["id"] in seen:
                    continue
                seen.add(card["id"])
                rows.append(card)

    _write_jsonl(config.CARDS_JSONL, rows)
    return len(rows)


def load_catalog() -> List[Dict]:
    if not config.CARDS_JSONL.exists():
        raise FileNotFoundError(
            f"No catalog at {config.CARDS_JSONL}. Run: python scripts/build_catalog.py"
        )
    with config.CARDS_JSONL.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
