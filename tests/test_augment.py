"""Sanity-check augmentation, and render a contact sheet to eyeball.

    python tests/test_augment.py

Augmentation quality is hard to unit-test meaningfully, so this does two things:
asserts the properties that must hold (shape, dtype, determinism, actual
variation), and writes a visual grid, because the real failure mode -- samples so
degraded the card is unrecognisable -- is only visible to a human.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                    # noqa: E402
from cardreader.catalog import fetch, images     # noqa: E402
from cardreader.data import augment as aug       # noqa: E402


def _sample_card() -> np.ndarray:
    cards = fetch.load_catalog()
    for card in cards:
        path = images.image_path(card, "small")
        if path.exists():
            buf = np.fromfile(str(path), dtype=np.uint8)
            art = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if art is not None:
                print(f"  using {card['id']} ({card['name']})")
                return cv2.resize(art, (config.CARD_W, config.CARD_H),
                                  interpolation=cv2.INTER_AREA)
    raise FileNotFoundError("no reference art available")


def check_properties(art: np.ndarray) -> bool:  # not a pytest test: a helper taking an image
    ok = True
    rng = np.random.default_rng(0)

    sample = aug.make_sample(art, rng, "medium")
    if sample.shape != (aug.INPUT_SIZE[1], aug.INPUT_SIZE[0], 3):
        print(f"  [FAIL] shape {sample.shape}, want {aug.INPUT_SIZE}")
        ok = False
    else:
        print(f"  [ok]   output shape {sample.shape}, dtype {sample.dtype}")

    # Same seed must reproduce the sample, or the dataset is not rebuildable.
    a = aug.make_sample(art, np.random.default_rng(42), "medium")
    b = aug.make_sample(art, np.random.default_rng(42), "medium")
    if not np.array_equal(a, b):
        print("  [FAIL] same seed produced different output")
        ok = False
    else:
        print("  [ok]   deterministic for a fixed seed")

    # Different seeds must actually differ, or augmentation is a no-op.
    c = aug.make_sample(art, np.random.default_rng(7), "medium")
    diff = float(np.abs(a.astype(np.float32) - c.astype(np.float32)).mean())
    if diff < 2.0:
        print(f"  [FAIL] different seeds barely differ (mean abs {diff:.2f})")
        ok = False
    else:
        print(f"  [ok]   seeds produce real variation (mean abs diff {diff:.1f})")

    # Severity must be monotonic: heavier => further from the clean image.
    clean = aug.preprocess(art).astype(np.float32)
    drift = {}
    for level in ("light", "medium", "heavy"):
        rng = np.random.default_rng(5)
        samples = [aug.make_sample(art, rng, level).astype(np.float32) for _ in range(12)]
        drift[level] = float(np.mean([np.abs(s - clean).mean() for s in samples]))
    if not (drift["light"] < drift["medium"] < drift["heavy"]):
        print(f"  [FAIL] severity not monotonic: {drift}")
        ok = False
    else:
        print(f"  [ok]   severity monotonic: light {drift['light']:.1f} < "
              f"medium {drift['medium']:.1f} < heavy {drift['heavy']:.1f}")

    # Degradation must not destroy the card: a pHash of the augmented sample
    # should still be closer to its own card than a coin flip (64/128 bits).
    from cardreader.match.phash import hamming, signature
    rng = np.random.default_rng(3)
    dists = []
    for _ in range(20):
        s = aug.augment(art, rng, "medium")
        s = cv2.resize(s, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_AREA)
        dists.append(int(hamming(signature(s), signature(art).reshape(1, -1))[0]))
    mean_d = float(np.mean(dists))
    if mean_d > 45:
        print(f"  [FAIL] medium augmentation destroys the card "
              f"(mean pHash distance {mean_d:.1f}/128)")
        ok = False
    else:
        print(f"  [ok]   card survives augmentation (mean pHash distance "
              f"{mean_d:.1f}/128, max {max(dists)})")
    return ok


def render_sheet(art: np.ndarray) -> None:
    """Contact sheet: one row per severity."""
    cols, cell = 8, 224
    rows = []
    for level in ("light", "medium", "heavy"):
        rng = np.random.default_rng(11)
        tiles = [aug.make_sample(art, rng, level) for _ in range(cols)]
        label = np.full((28, cell * cols, 3), 24, np.uint8)
        cv2.putText(label, level, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (240, 240, 240), 1, cv2.LINE_AA)
        rows.append(label)
        rows.append(np.hstack(tiles))

    clean = aug.preprocess(art)
    head = np.full((28, cell * cols, 3), 24, np.uint8)
    cv2.putText(head, "clean reference (gallery)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 230, 140), 1, cv2.LINE_AA)
    strip = np.hstack([clean] + [np.full((cell, cell, 3), 24, np.uint8)] * (cols - 1))

    sheet = np.vstack([head, strip] + rows)
    out = config.CAPTURES_DIR / "augmentation_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  [ok]   contact sheet -> {out}")


def main() -> int:
    print("Augmentation tests\n")
    try:
        art = _sample_card()
    except FileNotFoundError as exc:
        print(f"  [skip] {exc}")
        return 0

    print("\n properties:")
    ok = check_properties(art)
    print("\n visual:")
    render_sheet(art)
    print(f"\n{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
