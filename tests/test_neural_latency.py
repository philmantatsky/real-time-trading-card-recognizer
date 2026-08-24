"""Latency profile of the Windows -> WSL recognition path.

Distinguishes three things that a single average hides:
  * back-to-back requests (GPU stays at boost clocks)
  * spaced requests, as the live app actually issues them
  * transport cost, by comparing round-trip against the server's own timing

    python tests/test_neural_latency.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                          # noqa: E402
from cardreader.catalog import fetch, images           # noqa: E402
from cardreader.recognize.client import RemoteRecognizer  # noqa: E402


def main() -> int:
    cards = fetch.load_catalog()
    client = RemoteRecognizer(cards)
    if not client.connect():
        print("service unreachable; start it in WSL: bash /home/phill/run_service.sh")
        return 1

    card = next(c for c in cards if images.image_path(c, "small").exists())
    buf = np.fromfile(str(images.image_path(card, "small")), dtype=np.uint8)
    art = cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR),
                     (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_AREA)

    def run(n, gap=0.0, label=""):
        rt, srv = [], []
        for _ in range(n):
            if gap:
                time.sleep(gap)
            t0 = time.perf_counter()
            client.identify(art, top_k=5)
            rt.append((time.perf_counter() - t0) * 1000.0)
            srv.append(client.last_ms)
        rt, srv = np.array(rt), np.array(srv)
        print(f"  {label:<28} round-trip {rt.mean():6.2f} ms "
              f"(p95 {np.percentile(rt, 95):6.2f})   server {srv.mean():6.2f} ms   "
              f"transport {rt.mean() - srv.mean():6.2f} ms")
        return rt.mean()

    print("warming up ...")
    run(20, label="(warmup, ignored)")

    print("\nlatency:")
    tight = run(60, gap=0.0, label="back-to-back")
    run(30, gap=0.033, label="spaced 33ms (30 fps)")
    run(20, gap=0.20, label="spaced 200ms")
    run(12, gap=1.0, label="spaced 1s (idle GPU)")

    print(f"\n  JPEG payload: {len(cv2.imencode('.jpg', cv2.resize(art, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]) / 1024:.1f} KB "
          f"(raw would be {224 * 224 * 3 / 1024:.0f} KB)")
    print(f"\n  Best case {tight:.1f} ms. If spaced requests are much slower, the GPU")
    print("  is dropping clocks between calls -- which is fine, because the live app")
    print("  runs recognition on a background thread and never blocks the camera.")

    client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
