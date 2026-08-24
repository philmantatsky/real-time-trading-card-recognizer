"""Live camera recognizer.

    python -m cardreader.apps.live
    python -m cardreader.apps.live --camera 1 --show-warp

Keys:  q / Esc quit    s save the current crop    space freeze
"""

import argparse
import collections
import time
from typing import Deque, List, Optional

import cv2
import numpy as np

from .. import config
from ..catalog import fetch
from ..market import pricing
from ..match.phash import Match, PHashIndex
from ..recognize.worker import RecognitionWorker
from ..vision import debug as vision_debug
from ..vision import detect

# A match this far off is reported as "no confident match" rather than a guess.
#
# Calibrated by scripts/benchmark_baseline.py, not guessed. Correct matches sit
# at a median of 18 bits and wrong ones at 36, and 30 is the cutoff that best
# separates them -- the 'normal' and 'hard' severity runs independently agreed on
# it. At 30 the app keeps ~97% of correct matches while rejecting ~88% of wrong
# ones. Raising it to 34 mainly admits confident-but-wrong identifications.
MAX_ACCEPT_DISTANCE = 30

# Acceptance for the ArcFace model, measured on real photographs against the
# full 20,426-card gallery.
#
# ArcFace scores live on a completely different scale to the old triplet model,
# so the previous 0.85 would now reject everything. More importantly the raw
# score does NOT separate right from wrong on real photos:
#
#   correct   0.327, 0.409, 0.675
#   wrong     0.218, 0.310          <- 0.310 beats a correct 0.327
#
# The margin over the runner-up does separate them:
#
#   correct   1.19x, 1.47x, 1.48x
#   wrong     1.10x, 1.11x
#
# So acceptance needs BOTH a low absolute floor and a clear margin. A confident
# identification is one where the best match stands apart from the second best,
# not merely one with a high score.
#
# CAVEAT: calibrated on 5 real photos. Widen this evidence base before trusting
# it broadly -- it is a working rule, not a settled number.
MIN_ACCEPT_SCORE = 0.28
MIN_MARGIN_RATIO = 1.15

# Identity must hold across this many consecutive frames before it is trusted.
# Cheap way to kill the flicker you get while a hand-held card settles.
VOTE_WINDOW = 7
VOTE_MIN = 4

GREEN, AMBER, RED, WHITE = (80, 220, 100), (60, 200, 250), (70, 70, 235), (245, 245, 245)


class Stabilizer:
    """Majority vote over a sliding window of per-frame identifications."""

    def __init__(self, window: int = VOTE_WINDOW, minimum: int = VOTE_MIN):
        self.votes: Deque[Optional[str]] = collections.deque(maxlen=window)
        self.minimum = minimum
        self.best: Optional[Match] = None

    def update(self, match: Optional[Match]) -> Optional[Match]:
        card_id = match.card["id"] if match else None
        self.votes.append(card_id)

        counts = collections.Counter(v for v in self.votes if v)
        if not counts:
            self.best = None
            return None

        winner, hits = counts.most_common(1)[0]
        if hits < self.minimum:
            return self.best

        # Keep the sharpest observation of the winning card, not the latest.
        #
        # Ranked on `confidence`, which is the one quality measure BOTH match
        # types share and where higher is better in both: pHash exposes
        # 1 - distance/bits, the neural path exposes cosine similarity.
        # Comparing `.distance` here worked for pHash but crashed with
        # AttributeError the instant a neural match arrived -- i.e. only once a
        # card was successfully identified, which is the worst possible time.
        if match and match.card["id"] == winner:
            if self.best is None or self.best.card["id"] != winner \
                    or match.confidence > self.best.confidence:
                self.best = match
        return self.best


def _accept(results: List) -> bool:
    """Trust a neural identification only if it is both plausible AND decisive.

    The runner-up check is what does the real work: on real photos a correct
    match beats second place by >=1.19x while a wrong one manages only ~1.10x,
    even when their absolute scores overlap.
    """
    if not results:
        return False
    top = results[0]
    if top.score < MIN_ACCEPT_SCORE:
        return False
    if len(results) < 2:
        return True
    runner_up = results[1].score
    if runner_up <= 0:
        return True
    return (top.score / runner_up) >= MIN_MARGIN_RATIO


def _draw_panel(frame: np.ndarray, lines: List[tuple], origin=(12, 12)) -> None:
    """Translucent info panel; lines are (text, color, scale)."""
    pad, x, y = 10, origin[0], origin[1]
    heights = [int(28 * s) for _, _, s in lines]
    width = max(int(len(t) * 11 * s) for t, _, s in lines) + pad * 2
    height = sum(heights) + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cursor = y + pad
    for (text, color, scale), line_h in zip(lines, heights):
        cursor += line_h
        cv2.putText(frame, text, (x + pad, cursor - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, color, 1, cv2.LINE_AA)


def run(camera: int = 0, show_warp: bool = False, top_k: int = 3,
        use_neural: bool = True, debug: bool = False) -> int:
    print("Loading catalog ...")
    cards = fetch.load_catalog()

    # The pHash index stays loaded even when the neural service is up: it is the
    # fallback if the WSL service is not running, so the app degrades to 85%
    # accuracy instead of failing outright.
    index = None
    try:
        index = PHashIndex.load(cards)
        print(f"  pHash fallback: {len(index):,} cards")
    except FileNotFoundError:
        print("  pHash fallback unavailable (no index built)")

    worker = None
    if use_neural:
        worker = RecognitionWorker(cards)
        # The worker connects on its own thread; give it a moment so startup
        # reports the true state rather than "not yet".
        for _ in range(20):
            if worker.connected:
                break
            time.sleep(0.1)

        if worker.connected:
            print(f"  neural service: connected at {worker.client.host}:8765")
        else:
            print("  neural service: OFFLINE -- start it in WSL with")
            print("      bash /home/phill/run_service.sh")
            print("  falling back to pHash (it will reconnect automatically)")

    if index is None and worker is None:
        print("No recognizer available.")
        return 1

    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print(f"Could not open camera {camera}.")
        return 1

    config.ensure_dirs()
    stabilizer = Stabilizer()
    frame_times: Deque[float] = collections.deque(maxlen=30)
    frozen: Optional[np.ndarray] = None
    last_warp: Optional[np.ndarray] = None

    while True:
        started = time.time()

        if frozen is None:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
        else:
            frame = frozen.copy()

        # Clean copy taken before any overlay is drawn, so a saved scene shows
        # what the camera actually saw rather than our annotations on top of it.
        clean = frame.copy()

        if debug:
            detections, diag = detect.detect_cards(frame, max_cards=1,
                                                   diagnostics=True)
            found = detections[0] if detections else None
        else:
            found = detect.detect_one(frame)
            diag = None

        match = None
        neural = None

        if found is not None:
            last_warp = found.warped

            if worker is not None:
                # Hand the crop to the background thread and use whatever answer
                # is already available. Never blocks the camera.
                worker.submit(found.warped)
                results = worker.latest()
                if _accept(results):
                    neural = results[0]
                    match = neural

            if match is None and index is not None:
                results = index.query(found.warped, top_k=top_k)
                if results and results[0].distance <= MAX_ACCEPT_DISTANCE:
                    match = results[0]

            colour = GREEN if match else AMBER
            cv2.polylines(frame, [found.quad.astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        elif worker is not None:
            # Card left the frame -- drop the stale answer so the panel clears.
            worker.clear()

        stable = stabilizer.update(match)

        frame_times.append(time.time() - started)
        fps = 1.0 / max(np.mean(frame_times), 1e-6)

        if worker is not None and worker.connected:
            engine = f"TensorRT INT8  {worker.round_trip_ms:.0f} ms"
            gallery = f"{len(worker.client.by_id):,} cards"
        elif worker is not None:
            engine = "pHash (service offline)"
            gallery = f"{len(index):,} cards" if index else "-"
        else:
            engine = "pHash baseline"
            gallery = f"{len(index):,} cards" if index else "-"

        lines = [(f"{fps:4.1f} fps   {gallery}   {engine}", WHITE, 0.85)]
        if stable is not None:
            card = stable.card
            score_line = (f"score {stable.confidence:.3f}" if neural is not None
                          else f"distance {getattr(stable, 'distance', 0)}  "
                               f"conf {stable.confidence:.2%}")
            lines += [
                (card["name"], GREEN, 1.25),
                (f"{card.get('set_name')}  #{card.get('number')}/{card.get('set_total')}", WHITE, 0.95),
                (card.get("rarity") or "unknown rarity", WHITE, 0.95),
                (pricing.summary(card), GREEN, 1.05),
                (score_line, AMBER, 0.85),
            ]
        elif found is not None:
            lines.append(("card detected - no confident match", AMBER, 1.0))
        else:
            lines.append(("hold a card in view", RED, 1.0))

        _draw_panel(frame, lines)
        cv2.imshow("Pokemon Card Reader", frame)

        if show_warp and last_warp is not None:
            cv2.imshow("rectified", last_warp)

        if debug and diag is not None:
            cv2.imshow("detector debug", vision_debug.render(diag, frame.shape))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            frozen = None if frozen is not None else frame.copy()
        if key == ord("s"):
            # Save the WHOLE scene, not just the crop. When detection goes wrong
            # the crop is the symptom; the full frame is the only thing that
            # shows why -- background contrast, glare position, sleeve edge.
            stamp = int(time.time())
            saved = []

            raw = clean
            frame_path = config.CAPTURES_DIR / f"scene_{stamp}.png"
            cv2.imwrite(str(frame_path), raw)
            saved.append(frame_path.name)

            if last_warp is not None:
                crop_path = config.CAPTURES_DIR / f"crop_{stamp}.png"
                cv2.imwrite(str(crop_path), last_warp)
                saved.append(crop_path.name)

            if diag is not None:
                panel_path = config.CAPTURES_DIR / f"debug_{stamp}.png"
                cv2.imwrite(str(panel_path), vision_debug.render(diag, raw.shape))
                saved.append(panel_path.name)

            print(f"saved {', '.join(saved)}  ->  {config.CAPTURES_DIR}")

    if worker is not None:
        worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--show-warp", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--no-neural", action="store_true",
                        help="force the pHash baseline instead of the TensorRT service")
    parser.add_argument("--debug", action="store_true",
                        help="show what the detector sees and why it rejects shapes")
    args = parser.parse_args()
    return run(camera=args.camera, show_warp=args.show_warp, top_k=args.top_k,
               use_neural=not args.no_neural, debug=args.debug)


if __name__ == "__main__":
    raise SystemExit(main())
