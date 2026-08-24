"""Measure end-to-end baseline accuracy of the pHash recognizer.

Each trial takes a real reference image, degrades it the way a camera would
(perspective, defocus, exposure shift, sensor noise, glare, JPEG), composites it
into a scene, and then runs the *full* pipeline -- detect, rectify, retrieve --
and checks whether the right card came back.

    python scripts/benchmark_baseline.py --trials 300
    python scripts/benchmark_baseline.py --trials 300 --severity hard

IMPORTANT CAVEAT: the index is built from the same reference art these trials are
derived from, so this measures robustness to camera-style distortion, NOT
generalization to genuinely new photographs of physical cards. Real holofoil
glare, sleeve reflections and print wear are harsher than anything simulated
here. Treat this as an upper bound; the honest number needs real photos.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cardreader import config                  # noqa: E402
from cardreader.catalog import fetch, images   # noqa: E402
from cardreader.match.phash import PHashIndex  # noqa: E402
from cardreader.vision import detect           # noqa: E402

SEVERITY = {
    # tilt_px, blur, brightness, noise, glare, jpeg_quality
    "easy":   dict(tilt=25,  blur=1, bright=0.10, noise=3,  glare=0.00, jpeg=95),
    "normal": dict(tilt=60,  blur=3, bright=0.25, noise=8,  glare=0.25, jpeg=80),
    "hard":   dict(tilt=110, blur=5, bright=0.40, noise=16, glare=0.45, jpeg=60),
}


def degrade(card: np.ndarray, rng, cfg) -> np.ndarray:
    """Apply camera-like degradation to a clean card image."""
    out = card.astype(np.float32)

    # Exposure / contrast drift.
    gain = 1.0 + rng.uniform(-cfg["bright"], cfg["bright"])
    bias = rng.uniform(-cfg["bright"], cfg["bright"]) * 90.0
    out = out * gain + bias

    # Specular glare: a soft bright ellipse, the classic holofoil failure mode.
    if cfg["glare"] > 0:
        glare = np.zeros(card.shape[:2], np.float32)
        centre = (int(rng.uniform(0, card.shape[1])), int(rng.uniform(0, card.shape[0])))
        axes = (int(card.shape[1] * rng.uniform(0.15, 0.45)),
                int(card.shape[0] * rng.uniform(0.10, 0.30)))
        cv2.ellipse(glare, centre, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), sigmaX=card.shape[1] * 0.06)
        out += (glare[:, :, None] * cfg["glare"] * 255.0)

    out = np.clip(out, 0, 255).astype(np.uint8)

    if cfg["blur"] > 0:
        k = int(cfg["blur"]) * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), 0)

    if cfg["noise"] > 0:
        out = np.clip(out.astype(np.float32)
                      + rng.normal(0, cfg["noise"], out.shape), 0, 255).astype(np.uint8)

    if cfg["jpeg"] < 100:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg"])])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def build_scene(card: np.ndarray, rng, cfg, size=(1280, 720)) -> np.ndarray:
    """Composite a degraded card into a scene at a random perspective."""
    w, h = size
    # Dark matte background, as the README recommends for real use.
    scene = np.full((h, w, 3), 38, np.uint8)
    scene = np.clip(scene.astype(np.float32)
                    + rng.normal(0, 6, scene.shape), 0, 255).astype(np.uint8)

    card = cv2.resize(card, (config.CARD_W, config.CARD_H), interpolation=cv2.INTER_CUBIC)
    card = degrade(card, rng, cfg)

    cx, cy = w / 2 + rng.uniform(-70, 70), h / 2 + rng.uniform(-40, 40)
    half_w, half_h = config.CARD_W / 2, config.CARD_H / 2
    base = np.array([[cx - half_w, cy - half_h], [cx + half_w, cy - half_h],
                     [cx + half_w, cy + half_h], [cx - half_w, cy + half_h]], np.float32)
    jitter = rng.uniform(-cfg["tilt"], cfg["tilt"], (4, 2)).astype(np.float32)
    dst = base + jitter

    src = np.array([[0, 0], [config.CARD_W - 1, 0],
                    [config.CARD_W - 1, config.CARD_H - 1], [0, config.CARD_H - 1]],
                   np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, matrix, (w, h))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, (w, h))
    scene[mask > 0] = warped[mask > 0]
    return scene


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--severity", choices=tuple(SEVERITY), default="normal")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--all-severities", action="store_true")
    args = parser.parse_args()

    print("Loading catalog and index ...")
    cards = fetch.load_catalog()
    index = PHashIndex.load(cards)
    print(f"Index: {len(index)} cards\n")

    have_art = [c for c in index.cards if images.image_path(c, "small").exists()]
    levels = list(SEVERITY) if args.all_severities else [args.severity]

    for level in levels:
        cfg = SEVERITY[level]
        rng = np.random.default_rng(args.seed)
        picker = random.Random(args.seed)
        sample = picker.sample(have_art, min(args.trials, len(have_art)))

        top1 = top5 = detected = 0
        margins, latencies = [], []
        # Distances split by whether the top-1 hit was actually right. These two
        # distributions are what the live app's accept threshold has to separate.
        dist_right, dist_wrong = [], []
        started = time.time()

        for card in sample:
            path = images.image_path(card, "small")
            buf = np.fromfile(str(path), dtype=np.uint8)
            art = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if art is None:
                continue

            scene = build_scene(art, rng, cfg)

            found = detect.detect_one(scene)
            if found is None:
                continue
            detected += 1

            t0 = time.perf_counter()
            results = index.query(found.warped, top_k=5)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            ids = [r.card["id"] for r in results]
            if ids and ids[0] == card["id"]:
                top1 += 1
                dist_right.append(results[0].distance)
            elif ids:
                dist_wrong.append(results[0].distance)
            if card["id"] in ids:
                top5 += 1
            if len(results) > 1:
                margins.append(results[1].distance - results[0].distance)

        n = len(sample)
        elapsed = time.time() - started
        print(f"--- severity: {level} "
              f"(tilt {cfg['tilt']}px, blur {cfg['blur']}, glare {cfg['glare']}, "
              f"jpeg q{cfg['jpeg']}) ---")
        print(f"  trials            {n}")
        print(f"  card detected     {detected}/{n}  ({100.0 * detected / n:.1f}%)")
        print(f"  top-1 accuracy    {top1}/{n}  ({100.0 * top1 / n:.1f}%)")
        print(f"  top-5 accuracy    {top5}/{n}  ({100.0 * top5 / n:.1f}%)")
        if detected:
            print(f"  top-1 given found {100.0 * top1 / detected:.1f}%")
        if margins:
            print(f"  rank1->rank2 gap  median {int(np.median(margins))} bits "
                  f"(bigger = more decisive)")
        if latencies:
            print(f"  query latency     {np.mean(latencies):.2f} ms mean, "
                  f"{np.percentile(latencies, 95):.2f} ms p95")

        if dist_right and dist_wrong:
            right = np.array(dist_right)
            wrong = np.array(dist_wrong)
            print(f"  distance if right median {int(np.median(right))}, "
                  f"p90 {int(np.percentile(right, 90))}")
            print(f"  distance if wrong median {int(np.median(wrong))}, "
                  f"p10 {int(np.percentile(wrong, 10))}")

            # Pick the cutoff that maximises (correct accepted + wrong rejected).
            best_t, best_score = 0, -1.0
            for t in range(0, index.n_bits + 1):
                score = (right <= t).sum() + (wrong > t).sum()
                if score > best_score:
                    best_t, best_score = t, score
            kept = (right <= best_t).sum()
            leaked = (wrong <= best_t).sum()
            print(f"  best threshold    <={best_t} bits -> keeps {kept}/{len(right)} "
                  f"correct, lets through {leaked}/{len(wrong)} wrong")

        print(f"  wall time         {elapsed:.1f}s\n")

    print("NOTE: index is built from the same reference art, so these are an upper")
    print("bound on real-world accuracy. Real photos of physical cards will score")
    print("lower -- especially holofoils. This is the number TAO has to beat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
