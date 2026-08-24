"""Reproduce the two ways a sleeved card breaks detection.

1. GLARE  - a specular reflection blows out the border, the outline breaks, and
            no closed contour forms.
2. SLEEVE - the sleeve's own edge sits ~5% outside the card's and has almost the
            same proportions, so the detector can lock onto the sleeve instead.
            That still "succeeds", but the crop carries extra margin and no
            longer aligns with the gallery, so recognition degrades silently.

    python tests/test_sleeved.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from cardreader import config                          # noqa: E402
from cardreader.match.phash import hamming, signature   # noqa: E402
from cardreader.vision import detect                    # noqa: E402
from test_detect import make_card                       # noqa: E402

# A sleeve is 66x91mm around a 63x88mm card -> ~4.5% wider, ~3.4% taller.
SLEEVE_MARGIN_X = 0.045
SLEEVE_MARGIN_Y = 0.034


def build_scene(card, corners, sleeve=False, glare=0.0, rng=None,
                size=(1280, 720)):
    """Composite a card (optionally sleeved, optionally glared) onto a dark mat."""
    rng = rng or np.random.default_rng(0)
    w, h = size
    scene = np.full((h, w, 3), 34, np.uint8)

    layer = card.copy()
    if sleeve:
        # Sleeve: a slightly larger, slightly desaturated translucent border with
        # a visible lip at the top, like a real perfect-fit / penny sleeve.
        ch, cw = card.shape[:2]
        pad_x, pad_y = int(cw * SLEEVE_MARGIN_X), int(ch * SLEEVE_MARGIN_Y)
        layer = cv2.copyMakeBorder(card, pad_y, pad_y, pad_x, pad_x,
                                   cv2.BORDER_CONSTANT, value=(96, 96, 100))
        # Slight plastic haze over the whole thing.
        layer = cv2.addWeighted(layer, 0.93,
                                np.full_like(layer, 210), 0.07, 0)
        cv2.rectangle(layer, (0, 0), (layer.shape[1] - 1, layer.shape[0] - 1),
                      (120, 120, 124), 2)

    if glare > 0:
        # Specular streak: bright, low-saturation, crossing the border.
        mask = np.zeros(layer.shape[:2], np.float32)
        cx = int(layer.shape[1] * rng.uniform(0.25, 0.75))
        cy = int(layer.shape[0] * rng.uniform(0.25, 0.75))
        axes = (int(layer.shape[1] * 0.55), int(layer.shape[0] * 0.13))
        cv2.ellipse(mask, (cx, cy), axes, rng.uniform(20, 70), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=layer.shape[1] * 0.05)
        layer = np.clip(layer.astype(np.float32)
                        + mask[:, :, None] * glare * 255.0, 0, 255).astype(np.uint8)

    lh, lw = layer.shape[:2]
    src = np.array([[0, 0], [lw - 1, 0], [lw - 1, lh - 1], [0, lh - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    warped = cv2.warpPerspective(layer, m, (w, h))
    mask = cv2.warpPerspective(np.full((lh, lw), 255, np.uint8), m, (w, h))
    scene[mask > 0] = warped[mask > 0]
    return scene


def crop_quality(warped, card):
    """pHash distance between the rectified crop and the true card art."""
    ref = cv2.resize(card, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_AREA)
    return int(hamming(signature(warped), signature(ref).reshape(1, -1))[0])


def main() -> int:
    card = make_card(7)
    corners = np.array([[430, 90], [850, 90], [850, 680], [430, 680]], np.float32)
    rng = np.random.default_rng(2)

    cases = [
        ("bare card",          dict(sleeve=False, glare=0.0)),
        ("bare + glare",       dict(sleeve=False, glare=0.55)),
        ("sleeved",            dict(sleeve=True,  glare=0.0)),
        ("sleeved + glare",    dict(sleeve=True,  glare=0.55)),
        ("sleeved + hard glare", dict(sleeve=True, glare=0.85)),
    ]

    print("Sleeved-card detection\n")
    print(f"{'case':<22} {'found':>6} {'verdict':<14} {'crop match':>11}")
    print("-" * 60)

    panels = []
    for name, kw in cases:
        scene = build_scene(card, corners, rng=np.random.default_rng(2), **kw)
        dets, diag = detect.detect_cards(scene, max_cards=1, diagnostics=True)
        verdict = diag.candidates[0].verdict if diag.candidates else "no shapes"
        if dets:
            dist = crop_quality(dets[0].warped, card)
            quality = f"{dist}/128"
        else:
            quality = "-"
        print(f"{name:<22} {('yes' if dets else 'NO'):>6} {verdict:<14} {quality:>11}")

        vis = scene.copy()
        if dets:
            cv2.polylines(vis, [dets[0].quad.astype(np.int32)], True, (90, 230, 110), 3)
        cv2.putText(vis, name, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.resize(vis, (426, 240)))

    sheet = np.vstack([np.hstack(panels[:3]),
                       np.hstack(panels[3:] + [np.zeros_like(panels[0])])])
    out = config.CAPTURES_DIR / "sleeved.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nsheet -> {out}")
    print("\nA higher 'crop match' number means the rectified crop drifted from the")
    print("true card art -- that is the silent sleeve failure, where detection")
    print("succeeds but the crop is wrong.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
