"""End-to-end test of the Windows -> WSL recognition path.

This is the test that matters for the integration: it runs on Windows, crosses
the WSL boundary over localhost, hits the TensorRT INT8 engine, and searches the
full 20,426-card gallery -- the exact path the live camera app uses.

Start the service in WSL first:
    bash /home/phill/run_service.sh

    python tests/test_neural_client.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                          # noqa: E402
from cardreader.catalog import fetch, images           # noqa: E402
from cardreader.data import augment as aug             # noqa: E402
from cardreader.recognize.client import RemoteRecognizer  # noqa: E402


def load_card(card):
    path = images.image_path(card, "small")
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    art = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if art is None:
        return None
    # Same canvas the detector's rectified output uses.
    return cv2.resize(art, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_AREA)


def main() -> int:
    cards = fetch.load_catalog()
    client = RemoteRecognizer(cards)

    print("Neural recognition: Windows -> WSL -> TensorRT INT8\n")
    if not client.connect():
        print(f"  [FAIL] cannot reach the service at "
              f"{client.host}:{client.port}")
        print("         start it in WSL:  bash /home/phill/run_service.sh")
        return 1
    print(f"  [ok]   connected to {client.host}:{client.port}")

    have_art = [c for c in cards if images.image_path(c, "small").exists()]
    rng = np.random.default_rng(5)
    sample = [have_art[i] for i in rng.choice(len(have_art), 40, replace=False)]

    # --- clean art: should be near-perfect -------------------------------
    clean_hits, latencies = 0, []
    for card in sample:
        art = load_card(card)
        if art is None:
            continue
        t0 = time.perf_counter()
        results = client.identify(art, top_k=5)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if results and results[0].card["id"] == card["id"]:
            clean_hits += 1

    print(f"  [ok]   clean art:      {clean_hits}/{len(sample)} correct "
          f"({100.0 * clean_hits / len(sample):.1f}%)")
    print(f"         round-trip:    {np.mean(latencies):.2f} ms mean, "
          f"{np.percentile(latencies, 95):.2f} ms p95")
    print(f"         server-side:   {client.last_ms:.2f} ms")

    # --- camera-degraded: the realistic case ------------------------------
    for severity in ("light", "medium", "heavy"):
        rng2 = np.random.default_rng(11)
        hits, top5 = 0, 0
        for card in sample:
            art = load_card(card)
            if art is None:
                continue
            degraded = aug.augment(art, rng2, severity)
            results = client.identify(degraded, top_k=5)
            if results and results[0].card["id"] == card["id"]:
                hits += 1
            if any(r.card["id"] == card["id"] for r in results):
                top5 += 1
        print(f"  [ok]   {severity:<6} degraded: {hits}/{len(sample)} top-1 "
              f"({100.0 * hits / len(sample):.1f}%), "
              f"{top5}/{len(sample)} top-5")

    # --- score separation --------------------------------------------------
    art = load_card(sample[0])
    results = client.identify(art, top_k=3)
    print("\n  score separation on a clean card:")
    for r in results:
        print(f"    {r.card['id']:<16} {r.card['name'][:20]:<20} {r.score:.4f}")

    client.close()
    print("\nPASS" if clean_hits >= len(sample) * 0.9 else "\nFAIL")
    return 0 if clean_hits >= len(sample) * 0.9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
