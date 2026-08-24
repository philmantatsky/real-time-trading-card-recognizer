"""Download reference card art into a local cache.

Images are stored as ``data/images/<set_id>/<card_id>.png``. Downloads are
resumable: anything already on disk is skipped, so a killed run can just be
restarted.
"""

import concurrent.futures as futures
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import config

# `..net` is imported lazily (see the note in fetch.py): `image_path()` is pure
# path arithmetic and must stay usable in environments without `requests`.

_local = threading.local()


def _session():
    """One session per worker thread; requests.Session is not thread-safe."""
    if not hasattr(_local, "session"):
        from ..net import make_session
        _local.session = make_session(config.POKEMONTCG_API_KEY)
    return _local.session


def image_path(card: Dict, size: str = "small") -> Path:
    set_id = card.get("set_id") or "unknown"
    suffix = "" if size == "small" else f".{size}"
    return config.IMAGES_DIR / size / set_id / f"{card['id']}{suffix}.png"


def _download_one(card: Dict, size: str) -> Tuple[str, str]:
    """Returns (card_id, status) where status is 'ok' | 'skip' | 'no-url' | error."""
    url = card.get(f"image_{size}")
    if not url:
        return card["id"], "no-url"

    dest = image_path(card, size)
    if dest.exists() and dest.stat().st_size > 0:
        return card["id"], "skip"

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = _session().get(url, timeout=60)
        if resp.status_code != 200:
            return card["id"], f"http-{resp.status_code}"
        if not resp.content:
            return card["id"], "empty"
        # Write via temp file so a partial download is never mistaken for a
        # complete one on the next resume.
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(resp.content)
        tmp.replace(dest)
        return card["id"], "ok"
    except Exception as exc:  # noqa: BLE001 - report and continue the batch
        return card["id"], f"{type(exc).__name__}"


def download_images(
    cards: List[Dict],
    size: str = "small",
    workers: int = 8,
    progress=None,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Fetch reference art for ``cards``. Returns a status histogram."""
    config.ensure_dirs()
    if limit:
        cards = cards[:limit]

    stats: Dict[str, int] = {}
    done = 0
    total = len(cards)

    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_download_one, c, size) for c in cards]
        for job in futures.as_completed(jobs):
            _, status = job.result()
            # Collapse per-error-type noise into buckets for the summary line.
            stats[status] = stats.get(status, 0) + 1
            done += 1
            if progress and done % 50 == 0:
                progress(done, total, stats)

    if progress:
        progress(done, total, stats)
    return stats
