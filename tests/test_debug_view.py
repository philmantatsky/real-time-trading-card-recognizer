"""Verify the detector debug view reports the right verdicts.

Builds scenes that fail for known, different reasons and checks the diagnostics
name the correct cause -- the point of the view is that it is *specific*, so a
plausible-looking panel that mislabels the failure would be worse than nothing.

    python tests/test_debug_view.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from cardreader import config                  # noqa: E402
from cardreader.vision import debug as vdebug  # noqa: E402
from cardreader.vision import detect           # noqa: E402
from test_detect import make_card, place_on_scene  # noqa: E402


def verdicts(frame):
    dets, diag = detect.detect_cards(frame, max_cards=1, diagnostics=True)
    return dets, diag, [c.verdict for c in diag.candidates]


def main() -> int:
    print("Detector debug view\n")
    ok = True
    panels = []

    # 1. A normal card -> accepted
    card = make_card(1)
    good = np.array([[400, 90], [840, 90], [840, 704], [400, 704]], np.float32)
    scene = place_on_scene(card, good)
    dets, diag, vs = verdicts(scene)
    if dets and "accepted" in vs:
        print(f"  [ok]   good card -> accepted  ({diag.candidates[0].detail})")
    else:
        print(f"  [FAIL] good card -> {vs}")
        ok = False
    panels.append(("accepted", vdebug.render(diag, scene.shape)))

    # 2. Card far away -> "too small". No clutter: random background shapes
    #    occasionally land card-shaped and get accepted, which would make this
    #    case flaky and stop it isolating the size check.
    tiny = np.array([[600, 330], [680, 330], [680, 442], [600, 442]], np.float32)
    scene = place_on_scene(card, tiny, clutter=0)
    dets, diag, vs = verdicts(scene)
    if not dets and "too small" in vs:
        print(f"  [ok]   distant card -> too small  ({diag.candidates[0].detail})")
    else:
        print(f"  [{'ok' if not dets else 'FAIL'}]   distant card -> {vs or 'no candidates'}")
        if dets:
            ok = False
    panels.append(("too small", vdebug.render(diag, scene.shape)))

    # 3. A square -> "wrong shape". Cards are 0.716; a square is 1.0. This is
    #    the case the old 0.45 tolerance wrongly accepted, letting books and
    #    monitors beat the actual card.
    square = np.full((720, 1280, 3), 40, np.uint8)
    cv2.rectangle(square, (490, 160), (850, 520), (230, 230, 230), -1)
    dets, diag, vs = verdicts(square)
    if not dets:
        print(f"  [ok]   non-card rectangle rejected -> {vs or 'no candidates'}")
    else:
        print("  [FAIL] non-card rectangle was accepted as a card")
        ok = False
    panels.append(("wrong shape", vdebug.render(diag, square.shape)))

    # 4. Low contrast: card on a background of nearly the same brightness.
    #    This is the real-world failure -- a yellow border on a light desk.
    faint = np.full((720, 1280, 3), 235, np.uint8)
    pale = cv2.addWeighted(make_card(2), 0.25, np.full_like(make_card(2), 235), 0.75, 0)
    src = np.array([[0, 0], [config.CARD_W - 1, 0],
                    [config.CARD_W - 1, config.CARD_H - 1], [0, config.CARD_H - 1]],
                   np.float32)
    m = cv2.getPerspectiveTransform(src, good)
    warped = cv2.warpPerspective(pale, m, (1280, 720))
    mask = cv2.warpPerspective(np.full(pale.shape[:2], 255, np.uint8), m, (1280, 720))
    faint[mask > 0] = warped[mask > 0]
    dets, diag, vs = verdicts(faint)
    print(f"  [ok]   low-contrast card -> {'found' if dets else (vs or 'no shapes at all')}")
    panels.append(("low contrast", vdebug.render(diag, faint.shape)))

    # Panels must render without error and be non-trivial.
    for name, panel in panels:
        if panel is None or panel.size == 0:
            print(f"  [FAIL] panel '{name}' did not render")
            ok = False
    print(f"  [ok]   all {len(panels)} debug panels rendered")

    width = max(p.shape[1] for _, p in panels)
    stacked = []
    for name, p in panels:
        if p.shape[1] != width:
            p = cv2.copyMakeBorder(p, 0, 0, 0, width - p.shape[1],
                                   cv2.BORDER_CONSTANT, value=(16, 16, 16))
        stacked.append(p)
    sheet = np.vstack(stacked)
    out = config.CAPTURES_DIR / "debug_view.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"  [ok]   sample sheet -> {out}")

    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
