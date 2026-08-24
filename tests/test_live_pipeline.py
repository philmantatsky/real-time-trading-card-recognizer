"""Headless smoke test of the live app's per-frame path.

Runs detect -> match -> price -> overlay on a synthetic frame built from a real
catalog image, without opening a camera or a window. Catches wiring breaks in the
overlay (which draws real, variable-length price strings) that the unit tests for
the individual modules would not.

    python tests/test_live_pipeline.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from cardreader.apps import live                  # noqa: E402
from cardreader.catalog import fetch, images      # noqa: E402
from cardreader.market import pricing             # noqa: E402
from cardreader.match.phash import PHashIndex     # noqa: E402
from cardreader.vision import detect              # noqa: E402


def test_stabilizer() -> bool:
    """Majority voting should suppress single-frame flicker."""
    ok = True

    class FakeMatch:
        def __init__(self, cid, dist=5):
            self.card = {"id": cid, "name": cid}
            self.distance = dist
            self.confidence = 0.9

    stab = live.Stabilizer(window=7, minimum=4)
    for _ in range(3):
        stab.update(FakeMatch("a"))
    if stab.update(FakeMatch("a")) is None:
        print("  [FAIL] stabilizer: 4 consistent votes should confirm")
        ok = False
    else:
        print("  [ok]   stabilizer: confirms after 4 consistent votes")

    # One bad frame in a stable run must not flip the identity.
    held = stab.update(FakeMatch("b"))
    if held is None or held.card["id"] != "a":
        print(f"  [FAIL] stabilizer: single outlier flipped identity to {held}")
        ok = False
    else:
        print("  [ok]   stabilizer: single outlier does not flip identity")

    # A None (card left the frame) must not crash and must not invent a match.
    stab2 = live.Stabilizer(window=7, minimum=4)
    if stab2.update(None) is not None:
        print("  [FAIL] stabilizer: empty history should yield None")
        ok = False
    else:
        print("  [ok]   stabilizer: no votes -> None")

    # Regression: the stabilizer must accept NEURAL matches too. It originally
    # ranked candidates by `.distance`, which only pHash matches carry, so the
    # app crashed with AttributeError the moment the neural path identified a
    # card. The earlier tests missed it because they only fed pHash-shaped fakes.
    from cardreader.recognize.client import NeuralMatch
    stab3 = live.Stabilizer(window=7, minimum=2)
    try:
        for score in (0.91, 0.97, 0.88):
            best = stab3.update(
                NeuralMatch(card={"id": "base1-1", "name": "Alakazam"},
                            score=score, confidence=score)
            )
        if best is None or abs(best.confidence - 0.97) > 1e-6:
            print(f"  [FAIL] stabilizer: should keep the best neural observation, "
                  f"got {best and best.confidence}")
            ok = False
        else:
            print("  [ok]   stabilizer: accepts neural matches, keeps the best")
    except AttributeError as exc:
        print(f"  [FAIL] stabilizer crashed on a neural match: {exc}")
        ok = False

    # And a mixed stream must not crash either -- the app falls back to pHash
    # whenever the service drops, so both types can appear in one window.
    stab4 = live.Stabilizer(window=7, minimum=2)
    try:
        stab4.update(NeuralMatch(card={"id": "x", "name": "x"},
                                 score=0.9, confidence=0.9))
        stab4.update(FakeMatch("x"))
        print("  [ok]   stabilizer: survives mixed neural/pHash matches")
    except Exception as exc:  # noqa: BLE001 - any crash here is a failure
        print(f"  [FAIL] mixed matches crashed: {type(exc).__name__}: {exc}")
        ok = False

    return ok


def test_frame_path() -> bool:
    """Full per-frame path on a synthetic scene from a real card."""
    try:
        cards = fetch.load_catalog()
        index = PHashIndex.load(cards)
    except FileNotFoundError as exc:
        print(f"  [skip] {exc}")
        return True

    from benchmark_baseline import SEVERITY, build_scene  # noqa: E402

    rng = np.random.default_rng(3)
    target = next(c for c in index.cards
                  if images.image_path(c, "small").exists()
                  and pricing.raw_price(c) is not None)

    buf = np.fromfile(str(images.image_path(target, "small")), dtype=np.uint8)
    art = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    frame = build_scene(art, rng, SEVERITY["easy"])

    found = detect.detect_one(frame)
    if found is None:
        print("  [FAIL] frame path: no detection")
        return False
    print(f"  [ok]   detected card, warp {found.warped.shape[1]}x{found.warped.shape[0]}")

    results = index.query(found.warped, top_k=3)
    if not results or results[0].card["id"] != target["id"]:
        got = results[0].card["id"] if results else None
        print(f"  [FAIL] frame path: matched {got}, wanted {target['id']}")
        return False
    match = results[0]
    print(f"  [ok]   matched {match.card['name']} ({match.card['id']}) "
          f"distance {match.distance}")

    if match.distance > live.MAX_ACCEPT_DISTANCE:
        print(f"  [FAIL] distance {match.distance} exceeds accept threshold "
              f"{live.MAX_ACCEPT_DISTANCE}")
        return False
    print(f"  [ok]   within accept threshold ({live.MAX_ACCEPT_DISTANCE})")

    price = pricing.summary(match.card)
    print(f"  [ok]   price line: {price}")

    # The overlay sizes its panel from the text, so a long price string is the
    # realistic way to break it.
    canvas = frame.copy()
    cv2.polylines(canvas, [found.quad.astype(np.int32)], True, live.GREEN, 2)
    live._draw_panel(canvas, [
        (f"30.0 fps   {len(index)} cards   phash baseline", live.WHITE, 0.85),
        (match.card["name"], live.GREEN, 1.25),
        (f"{match.card.get('set_name')}  #{match.card.get('number')}", live.WHITE, 0.95),
        (match.card.get("rarity") or "unknown rarity", live.WHITE, 0.95),
        (price, live.GREEN, 1.05),
        (f"distance {match.distance}  conf {match.confidence:.2%}", live.AMBER, 0.85),
    ])
    if canvas.shape != frame.shape:
        print("  [FAIL] overlay changed frame shape")
        return False
    print("  [ok]   overlay rendered without error")

    out = Path(__file__).resolve().parent.parent / "data" / "captures" / "pipeline_smoke.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    print(f"  [ok]   wrote {out.name} for visual inspection")
    return True


def main() -> int:
    print("Live pipeline smoke test\n")
    print(" stabilizer:")
    a = test_stabilizer()
    print("\n frame path:")
    b = test_frame_path()
    print(f"\n{'PASS' if a and b else 'FAIL'}")
    return 0 if (a and b) else 1


if __name__ == "__main__":
    raise SystemExit(main())
