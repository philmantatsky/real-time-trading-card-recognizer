"""Verify the environment: TLS, catalog API, cameras, GPU.

    python scripts/check_env.py
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config  # noqa: E402


def check(label: str, fn) -> bool:
    try:
        detail = fn()
        print(f"  [ok]   {label}: {detail}")
        return True
    except Exception as exc:  # noqa: BLE001 - this script reports, never raises
        print(f"  [FAIL] {label}: {type(exc).__name__}: {exc}")
        return False


def _tls():
    from cardreader.net import make_session
    resp = make_session(config.POKEMONTCG_API_KEY).get(
        f"{config.POKEMONTCG_API}/sets", params={"pageSize": 1}, timeout=45
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    return f"pokemontcg.io reachable, {resp.json().get('totalCount')} sets"


def _ca_bundle():
    if not config.CA_BUNDLE.exists():
        raise FileNotFoundError(str(config.CA_BUNDLE))
    return f"{config.CA_BUNDLE.stat().st_size} bytes"


def _opencv():
    import cv2
    return f"opencv {cv2.__version__}"


def _cameras():
    import cv2
    found = []
    for i in range(4):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append(f"{i}:{frame.shape[1]}x{frame.shape[0]}")
        cap.release()
    if not found:
        raise RuntimeError("no camera responded on indices 0-3")
    return ", ".join(found)


def _gpu():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )
    if out.returncode != 0:
        raise RuntimeError("nvidia-smi failed")
    return out.stdout.strip()


def _catalog():
    from cardreader.catalog import fetch
    cards = fetch.load_catalog()
    return f"{len(cards)} cards in {config.CARDS_JSONL.name}"


def _index():
    from cardreader.catalog import fetch
    from cardreader.match.phash import PHashIndex
    index = PHashIndex.load(fetch.load_catalog())
    return f"{len(index)} cards indexed"


def main() -> int:
    print(f"Pokemon Card Reader - environment check\n  root: {config.ROOT}\n")

    print("Core:")
    core = [
        check("CA bundle", _ca_bundle),
        check("TLS / catalog API", _tls),
        check("OpenCV", _opencv),
    ]

    print("\nHardware:")
    check("GPU", _gpu)
    check("Camera", _cameras)

    print("\nData (built by scripts/build_catalog.py + build_index.py):")
    check("Catalog", _catalog)
    check("Index", _index)

    print()
    if all(core):
        print("Core environment OK.")
        return 0
    print("Core environment has failures - fix those first.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
