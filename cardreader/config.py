"""Project-wide paths, constants and environment wiring.

Importing this module has one side effect: it points Python's TLS stack at the
local CA bundle (see ``certs/ca-bundle.pem``). This machine runs Avast Web/Mail
Shield, which intercepts TLS and presents its own root CA. That root is trusted
by Windows but is absent from certifi's bundle, so every ``requests`` call fails
with CERTIFICATE_VERIFY_FAILED until we merge it in.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CERTS_DIR = ROOT / "certs"
CA_BUNDLE = CERTS_DIR / "ca-bundle.pem"

DATA_DIR = ROOT / "data"
CATALOG_DIR = DATA_DIR / "catalog"
IMAGES_DIR = DATA_DIR / "images"
INDEX_DIR = DATA_DIR / "index"
CAPTURES_DIR = DATA_DIR / "captures"

# Per-set checkpoints. Fetching at set granularity keeps the catalog build
# resumable, so a flaky API response costs one set instead of the whole run.
BY_SET_DIR = CATALOG_DIR / "by_set"

CARDS_JSONL = CATALOG_DIR / "cards.jsonl"
SETS_JSON = CATALOG_DIR / "sets.json"
PHASH_INDEX = INDEX_DIR / "phash.npz"

# Pokemon cards are 63mm x 88mm -> 0.7159 aspect. The canonical rectified size
# below keeps that ratio (440/614 = 0.7166) and is a convenient multiple for
# downstream 224x224 backbone crops.
CARD_W, CARD_H = 440, 614
CARD_ASPECT = 63.0 / 88.0

POKEMONTCG_API = "https://api.pokemontcg.io/v2"

# Optional; raises the pokemontcg.io rate limit from 1k/day to 20k/day.
POKEMONTCG_API_KEY = os.environ.get("POKEMONTCG_API_KEY", "").strip()


def _apply_ca_bundle() -> None:
    """Make requests/urllib trust the local bundle if it has been generated."""
    if not CA_BUNDLE.exists():
        return
    path = str(CA_BUNDLE)
    # Only set if unset, so an explicit override from the shell still wins.
    os.environ.setdefault("SSL_CERT_FILE", path)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", path)


def ensure_dirs() -> None:
    for d in (DATA_DIR, CATALOG_DIR, IMAGES_DIR, INDEX_DIR, CAPTURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


_apply_ca_bundle()
