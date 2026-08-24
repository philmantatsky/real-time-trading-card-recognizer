"""Detector tests using synthetic scenes.

A synthetic card is a known rectangle warped by a known homography onto a
cluttered background. That gives us ground-truth corners, so we can assert the
detector recovers them -- and that the rectified output really is the original
card image again.

    python tests/test_detect.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                      # noqa: E402
from cardreader.vision import detect               # noqa: E402
from cardreader.match.phash import hamming, signature  # noqa: E402

rng = np.random.default_rng(1234)


def make_card(seed: int = 0) -> np.ndarray:
    """A fake card with a real card's layout: yellow border, art window, text.

    The border is a *filled* bright band, as on a real Pokemon card. That detail
    matters: a low-contrast border lets Canny lock onto the border's inner edge
    instead of the card's outline, which insets every corner by the border width.
    """
    local = np.random.default_rng(seed)

    # Pokemon border yellow, in BGR.
    card = np.full((config.CARD_H, config.CARD_W, 3), (40, 205, 240), np.uint8)

    inset = 22
    face = tuple(int(c) for c in local.integers(170, 235, 3))
    cv2.rectangle(card, (inset, inset),
                  (config.CARD_W - 1 - inset, config.CARD_H - 1 - inset), face, -1)

    # Artwork window with random blobs, matching phash.ART_BOX.
    x0, y0 = int(0.06 * config.CARD_W), int(0.11 * config.CARD_H)
    x1, y1 = int(0.94 * config.CARD_W), int(0.54 * config.CARD_H)
    cv2.rectangle(card, (x0, y0), (x1, y1), (250, 250, 250), -1)
    for _ in range(14):
        centre = (int(local.integers(x0, x1)), int(local.integers(y0, y1)))
        colour = tuple(int(c) for c in local.integers(0, 255, 3))
        cv2.circle(card, centre, int(local.integers(12, 55)), colour, -1)

    for i in range(5):
        y = int(0.60 * config.CARD_H) + i * 26
        cv2.rectangle(card, (x0, y), (x0 + int(local.integers(90, 330)), y + 12),
                      (60, 60, 60), -1)
    return card


def place_on_scene(card: np.ndarray, corners: np.ndarray,
                   size=(1280, 720), clutter: int = 6) -> np.ndarray:
    """Warp the card onto a textured background at the given corners.

    Clutter is kept clear of the card's bounding box by a margin. Shapes drawn
    flush against the card would weld to its border in the edge map, and no
    contour-based detector can separate them again -- that is a lighting/staging
    problem, not something the detector should be tuned against.
    """
    w, h = size
    scene = rng.integers(30, 90, (h, w, 3), dtype=np.uint8)

    x0, y0 = corners[:, 0].min() - 40, corners[:, 1].min() - 40
    x1, y1 = corners[:, 0].max() + 40, corners[:, 1].max() + 40

    placed = 0
    guard = 0
    while placed < clutter and guard < 200:
        guard += 1
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        size_ = int(rng.integers(30, 110))
        if (cx + size_ > x0 and cx - size_ < x1) and (cy + size_ > y0 and cy - size_ < y1):
            continue
        colour = tuple(int(c) for c in rng.integers(0, 140, 3))
        cv2.rectangle(scene, (cx - size_, cy - size_), (cx + size_, cy + size_), colour, -1)
        placed += 1

    src = np.array([[0, 0], [config.CARD_W - 1, 0],
                    [config.CARD_W - 1, config.CARD_H - 1], [0, config.CARD_H - 1]],
                   np.float32)
    matrix = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    warped = cv2.warpPerspective(card, matrix, (w, h))

    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, (w, h))
    scene[mask > 0] = warped[mask > 0]
    return scene


def corner_error(found: np.ndarray, truth: np.ndarray) -> float:
    """Mean corner distance, minimised over the 4 cyclic rotations of the quad."""
    best = float("inf")
    for shift in range(4):
        rolled = np.roll(found, shift, axis=0)
        best = min(best, float(np.linalg.norm(rolled - truth, axis=1).mean()))
    return best


def test_upright() -> bool:
    card = make_card(1)
    truth = np.array([[400, 90], [840, 90], [840, 704], [400, 704]], np.float32)
    found = detect.detect_one(place_on_scene(card, truth))

    if found is None:
        print("  [FAIL] upright: no detection")
        return False
    err = corner_error(found.quad, truth)
    ok = err < 6.0
    print(f"  [{'ok' if ok else 'FAIL'}]   upright: corner error {err:.2f}px")
    return ok


def test_perspective() -> bool:
    """Card tilted in 3D -- the case rectification exists to undo."""
    card = make_card(2)
    # Keystone: card tilted back, top edge farther from the camera. Aspect goes
    # 0.716 -> ~0.87, a realistic hand-held angle rather than a 45deg extreme.
    truth = np.array([[450, 125], [830, 125], [880, 655], [400, 655]], np.float32)
    found = detect.detect_one(place_on_scene(card, truth))

    if found is None:
        print("  [FAIL] perspective: no detection")
        return False
    err = corner_error(found.quad, truth)
    ok = err < 8.0
    print(f"  [{'ok' if ok else 'FAIL'}]   perspective: corner error {err:.2f}px")
    return ok


def test_rectification_recovers_card() -> bool:
    """The warped crop should hash close to the original, undistorted card."""
    card = make_card(3)
    # Realistic hand-held tilt (aspect ~0.81). The quad this replaced measured
    # 0.995 -- essentially a square, i.e. a card seen at ~45 degrees. Supporting
    # that required an aspect tolerance so loose it also accepted books, monitors
    # and shadows as cards, which is a much worse failure in a real room.
    truth = np.array([[450, 125], [830, 125], [880, 655], [400, 655]], np.float32)
    found = detect.detect_one(place_on_scene(card, truth))

    if found is None:
        print("  [FAIL] rectification: no detection")
        return False

    dist = int(hamming(signature(found.warped), signature(card).reshape(1, -1))[0])
    ok = dist <= 12
    print(f"  [{'ok' if ok else 'FAIL'}]   rectification: hash distance {dist}/128 "
          f"vs the true card")
    return ok


def test_rotated_90() -> bool:
    """A card lying sideways must still come back portrait."""
    card = make_card(4)
    truth = np.array([[300, 180], [914, 180], [914, 620], [300, 620]], np.float32)
    found = detect.detect_one(place_on_scene(card, truth))

    if found is None:
        print("  [FAIL] rotated: no detection")
        return False
    h, w = found.warped.shape[:2]
    ok = (h, w) == (config.CARD_H, config.CARD_W)
    print(f"  [{'ok' if ok else 'FAIL'}]   rotated 90deg: output {w}x{h} (want "
          f"{config.CARD_W}x{config.CARD_H} portrait)")
    return ok


def test_no_card() -> bool:
    """Background clutter alone must not produce a detection."""
    scene = rng.integers(30, 90, (720, 1280, 3), dtype=np.uint8)
    for _ in range(10):
        p1 = (int(rng.integers(0, 1280)), int(rng.integers(0, 720)))
        cv2.circle(scene, p1, int(rng.integers(20, 70)),
                   tuple(int(c) for c in rng.integers(0, 200, 3)), -1)

    found = detect.detect_cards(scene, max_cards=1)
    ok = len(found) == 0
    print(f"  [{'ok' if ok else 'FAIL'}]   no-card scene: {len(found)} detections "
          f"(want 0)")
    return ok


def test_index_roundtrip() -> bool:
    """A small index must return the right card for a rectified query."""
    from cardreader.match.phash import PHashIndex

    cards = [make_card(i) for i in range(60)]
    meta = [{"id": f"test-{i}", "name": f"Card {i}"} for i in range(60)]
    index = PHashIndex(np.vstack([signature(c) for c in cards]), meta)

    target = 23
    # Realistic hand-held tilt (aspect ~0.81). The quad this replaced measured
    # 0.995 -- essentially a square, i.e. a card seen at ~45 degrees. Supporting
    # that required an aspect tolerance so loose it also accepted books, monitors
    # and shadows as cards, which is a much worse failure in a real room.
    truth = np.array([[450, 125], [830, 125], [880, 655], [400, 655]], np.float32)
    found = detect.detect_one(place_on_scene(cards[target], truth))
    if found is None:
        print("  [FAIL] index roundtrip: no detection")
        return False

    top = index.query(found.warped, top_k=1)[0]
    ok = top.card["id"] == f"test-{target}"
    print(f"  [{'ok' if ok else 'FAIL'}]   index roundtrip: got {top.card['id']} "
          f"(want test-{target}), distance {top.distance}")
    return ok


def main() -> int:
    print("Detector + matcher tests (synthetic)\n")
    results = [
        test_upright(),
        test_perspective(),
        test_rotated_90(),
        test_rectification_recovers_card(),
        test_no_card(),
        test_index_roundtrip(),
    ]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
