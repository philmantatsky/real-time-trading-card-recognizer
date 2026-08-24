"""Run the detector over the real photographs saved from the live app.

Synthetic scenes are guesses; these are actual sleeved and toploadered cards on
a real desk under real lighting. This is the honest measure of whether a
detection change helps.

    python tests/test_real_captures.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cardreader import config                  # noqa: E402
from cardreader.vision import detect           # noqa: E402


def main() -> int:
    scenes = sorted((config.CAPTURES_DIR).glob("scene_*.png"))
    if not scenes:
        print("  [skip] no scene_*.png captures yet -- press 's' in the live app")
        return 0

    print(f"Real captures: {len(scenes)} scenes\n")
    print(f"{'scene':<22} {'found':>6} {'area':>7} {'ratio':>6} {'ms':>6}  verdict")
    print("-" * 72)

    found_count = 0
    times = []
    panels = []

    for path in scenes:
        img = cv2.imread(str(path))
        if img is None:
            continue

        t0 = time.perf_counter()
        dets, diag = detect.detect_cards(img, max_cards=1, diagnostics=True)
        elapsed = (time.perf_counter() - t0) * 1000.0
        times.append(elapsed)

        if dets:
            found_count += 1
            d = dets[0]
            verdict = "accepted"
            area, ratio = f"{d.area_frac:.0%}", f"{d.aspect:.2f}"
        else:
            verdict = diag.candidates[0].verdict if diag.candidates else "no shapes"
            area = ratio = "-"

        print(f"{path.stem:<22} {('yes' if dets else 'NO'):>6} {area:>7} "
              f"{ratio:>6} {elapsed:>6.1f}  {verdict}")

        vis = cv2.resize(img, (426, 240))
        if dets:
            q = (dets[0].quad * (426.0 / img.shape[1])).astype(np.int32)
            cv2.polylines(vis, [q], True, (90, 230, 110), 2, cv2.LINE_AA)
        else:
            cv2.putText(vis, "MISS", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (70, 70, 235), 2, cv2.LINE_AA)
        panels.append(vis)

    rate = 100.0 * found_count / len(scenes)
    print(f"\n  detected {found_count}/{len(scenes)} ({rate:.0f}%)   "
          f"{np.mean(times):.1f} ms mean per frame")

    rows = [np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)]
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1],
                               cv2.BORDER_CONSTANT, value=(20, 20, 20))
            for r in rows]
    out = config.CAPTURES_DIR / "real_results.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  sheet -> {out}")

    # Frame budget still matters: two edge channels cost more than one.
    budget_ok = np.percentile(times, 95) < 33.0
    print(f"  [{'ok' if budget_ok else 'WARN'}] p95 {np.percentile(times, 95):.1f} ms "
          f"(30 fps budget is 33 ms)")

    return 0 if found_count >= len(scenes) * 0.75 else 1


if __name__ == "__main__":
    raise SystemExit(main())
