"""Browser UI for the live recognizer.

    python -m cardreader.apps.web
    python -m cardreader.apps.web --camera 1 --port 8000

Serves http://localhost:8000 with the camera feed and a card panel that
PERSISTS after the card leaves the frame -- the point of the web UI over the
cv2 overlay, where anything drawn on a frame vanishes with the frame.

Deliberately stdlib-only (ThreadingHTTPServer + Server-Sent Events, no
FastAPI/uvicorn/websockets):
  * three endpoints do not justify two frameworks in requirements.txt;
  * SSE reconnects automatically in every browser, which a raw WebSocket
    does not -- and events here flow one way, server to page.

Endpoints:
    /              the page (cardreader/apps/static/index.html)
    /stream.mjpg   camera as multipart/x-mixed-replace MJPEG
    /events        SSE: throttled status + scan commits + snapshot on connect
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .. import config
from ..catalog import fetch
from ..market import pricing
from ..match.phash import PHashIndex
from ..recognize.worker import RecognitionWorker
from ..vision import detect
from .live import MAX_ACCEPT_DISTANCE, VOTE_MIN, VOTE_WINDOW, Stabilizer, _accept

STATIC_DIR = Path(__file__).parent / "static"
JPEG_QUALITY = 80

# A card must be absent this long before the next confirmation counts as a NEW
# presentation (history entry). While the same presentation continues, identity
# changes REVISE the last entry instead of appending: on the very first live
# run a Ninetales V flickered to a wrong stable identity and back within
# seconds, and append-on-change booked it as three scans worth $20.97.
# 1.5 s is ~2x the vote window at 10 fps, and shorter than any deliberate
# card swap.
REARM_SECONDS = 1.5

# Decision log for threshold calibration. The acceptance thresholds in live.py
# were calibrated on 5 real photos OF CARDS -- nobody ever measured what a
# quad found in room furniture scores, and on first deployment the app sat
# alone and "identified" cards in an empty room. Every accept/reject decision
# goes here (sampled), and every commit saves its scene + crop, so the commit
# bar can be set from measured phantom data instead of guesses.
DECISION_LOG_EVERY = 5          # log every Nth judged frame (~2 Hz at 10 fps)
WEB_SCANS_DIR = config.CAPTURES_DIR / "web_scans"


def _price_payload(card: Dict) -> Optional[Dict]:
    price = pricing.raw_price(card)
    if price is None:
        return None
    return {
        "amount": price.amount,
        "symbol": price.symbol,
        "variant": price.variant,
        "source": price.source,
        "age_days": price.age_days(),
        "url": price.url,
    }


def _card_payload(card: Dict, confidence: float) -> Dict:
    return {
        "id": card["id"],
        "name": card["name"],
        "set_name": card.get("set_name"),
        "number": card.get("number"),
        "set_total": card.get("set_total"),
        "rarity": card.get("rarity"),
        "artist": card.get("artist"),
        "released": card.get("released"),
        "image": card.get("image_large") or card.get("image_small"),
        "confidence": round(float(confidence), 4),
        "price": _price_payload(card),
    }


class ScanState:
    """Everything the page can see, behind one lock.

    The camera thread writes; HTTP threads read. `frame_seq` lets MJPEG
    clients block until a genuinely new frame exists instead of re-sending
    or busy-polling.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.jpeg: Optional[bytes] = None
        self.frame_seq = 0
        self.status: Dict = {"detected": False}
        self.committed: Optional[Dict] = None
        self.history: List[Dict] = []
        self.event_seq = 0

    def set_frame(self, jpeg: bytes) -> None:
        with self.new_frame:
            self.jpeg = jpeg
            self.frame_seq += 1
            self.new_frame.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 1.0):
        with self.new_frame:
            if self.frame_seq == last_seq:
                self.new_frame.wait(timeout)
            return self.jpeg, self.frame_seq

    def set_status(self, status: Dict) -> None:
        with self.lock:
            self.status = status

    def commit(self, scan: Dict, replace: bool = False) -> None:
        """Append a scan, or revise the last one when the same physical card
        was re-judged mid-presentation (replace=True)."""
        with self.lock:
            self.committed = scan
            if replace and self.history:
                self.history[-1] = scan
            else:
                self.history.append(scan)
            self.event_seq += 1

    def snapshot(self) -> Dict:
        with self.lock:
            total = sum((s["card"].get("price") or {}).get("amount") or 0.0
                        for s in self.history
                        if (s["card"].get("price") or {}).get("symbol") == "$")
            return {
                "type": "snapshot",
                "committed": self.committed,
                "history": list(self.history),
                "total_usd": round(total, 2),
                "event_seq": self.event_seq,
            }


class CameraLoop(threading.Thread):
    """The live.py pipeline, minus cv2 windows: detect -> identify -> commit."""

    daemon = True

    def __init__(self, state: ScanState, camera: int, use_neural: bool = True):
        super().__init__(name="camera-loop")
        self.state = state
        self.camera = camera
        self.use_neural = use_neural
        self.stop_flag = threading.Event()
        self.error: Optional[str] = None

    def run(self) -> None:  # noqa: C901 - one linear pipeline, mirrors live.py
        cards = fetch.load_catalog()

        index = None
        try:
            index = PHashIndex.load(cards)
        except FileNotFoundError:
            pass

        worker = RecognitionWorker(cards) if self.use_neural else None

        cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            self.error = f"could not open camera {self.camera}"
            return

        stabilizer = Stabilizer()
        frame_times = []
        last_commit_id: Optional[str] = None
        last_seen = 0.0        # when a card was last in frame
        armed = True           # may the next confirmation create a scan?

        WEB_SCANS_DIR.mkdir(parents=True, exist_ok=True)
        decision_log = open(WEB_SCANS_DIR / "decisions.jsonl", "a")
        judged = 0

        while not self.stop_flag.is_set():
            started = time.time()
            ok, frame = cap.read()
            if not ok:
                self.error = "camera read failed"
                break

            # Clean copy before any overlay: saved evidence must show what the
            # camera saw, not our annotations on top of it.
            clean = frame.copy()

            found = detect.detect_one(frame)
            match = None
            neural = None

            if found is not None:
                last_seen = started
                if worker is not None:
                    worker.submit(found.warped)
                    results = worker.latest()
                    if _accept(results):
                        neural = results[0]
                        match = neural
                    if results:
                        judged += 1
                        if judged % DECISION_LOG_EVERY == 0:
                            runner = (results[1].score
                                      if len(results) > 1 else None)
                            decision_log.write(json.dumps({
                                "ts": round(started, 2),
                                "top_id": results[0].card["id"],
                                "top_name": results[0].card["name"],
                                "top": round(float(results[0].score), 4),
                                "runner": round(float(runner), 4)
                                          if runner is not None else None,
                                "margin": round(float(results[0].score / runner), 3)
                                          if runner else None,
                                "accepted": match is not None,
                            }) + "\n")
                            decision_log.flush()
                if match is None and index is not None:
                    results = index.query(found.warped, top_k=3)
                    if results and results[0].distance <= MAX_ACCEPT_DISTANCE:
                        match = results[0]
                colour = (80, 220, 100) if match else (60, 200, 250)
                cv2.polylines(frame, [found.quad.astype(np.int32)], True,
                              colour, 2, cv2.LINE_AA)
            else:
                if worker is not None:
                    worker.clear()
                # Absence re-arms the same card for a fresh history entry.
                if started - last_seen > REARM_SECONDS:
                    armed = True
                    stabilizer.votes.clear()

            stable = stabilizer.update(match)

            if stable is not None:
                card_id = stable.card["id"]
                if armed or card_id != last_commit_id:
                    self.state.commit({
                        "type": "scan",
                        "card": _card_payload(stable.card, stable.confidence),
                        "via": "neural" if neural is not None else "phash",
                        "ts": time.time(),
                    }, replace=not armed)
                    last_commit_id = card_id
                    armed = False
                    # Evidence: what did the camera actually see when this
                    # was booked? Indispensable for judging phantom commits.
                    stamp = int(started * 1000)
                    if found is not None:
                        cv2.imwrite(str(WEB_SCANS_DIR / f"{stamp}_scene.jpg"),
                                    clean, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        cv2.imwrite(str(WEB_SCANS_DIR / f"{stamp}_crop.png"),
                                    found.warped)
                        decision_log.write(json.dumps({
                            "ts": round(started, 2), "commit": card_id,
                            "name": stable.card["name"],
                            "confidence": round(float(stable.confidence), 4),
                            "files": f"{stamp}_scene.jpg,{stamp}_crop.png",
                        }) + "\n")
                        decision_log.flush()

            frame_times.append(time.time() - started)
            if len(frame_times) > 30:
                frame_times.pop(0)

            # What "identifying" actually is: the leading candidate's votes.
            counts = {}
            for vote in stabilizer.votes:
                if vote:
                    counts[vote] = counts.get(vote, 0) + 1
            leader_hits = max(counts.values()) if counts else 0

            connected = bool(worker is not None and worker.connected)
            self.state.set_status({
                "detected": found is not None,
                "fps": round(1.0 / max(float(np.mean(frame_times)), 1e-6), 1),
                "engine": "TensorRT INT8" if connected else "pHash fallback",
                "service_online": connected,
                "rtt_ms": round(worker.round_trip_ms, 1) if connected else None,
                "gallery": len(worker.client.by_id) if connected
                           else (len(index) if index else 0),
                "votes": leader_hits, "votes_needed": VOTE_MIN,
                "votes_window": VOTE_WINDOW,
            })

            ok, jpeg = cv2.imencode(".jpg", frame,
                                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                self.state.set_frame(jpeg.tobytes())

        decision_log.close()
        if worker is not None:
            worker.stop()
        cap.release()


def make_handler(state: ScanState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):  # keep the terminal readable
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream.mjpg":
                self._stream()
            elif self.path == "/events":
                self._events()
            else:
                self.send_error(404)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpeg, seq = state.wait_frame(seq)
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\n"
                                     b"Content-Type: image/jpeg\r\n"
                                     b"Content-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionError, OSError):
                pass  # client closed the tab

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def send(payload: Dict):
                data = json.dumps(payload)
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()

            try:
                # New client gets the whole world first, so a reload after an
                # hour of scanning shows the same session, not a blank page.
                send(state.snapshot())
                seen = state.snapshot()["event_seq"]
                while True:
                    time.sleep(0.2)
                    snap = state.snapshot()
                    if snap["event_seq"] != seen:
                        seen = snap["event_seq"]
                        send(snap)
                    else:
                        with state.lock:
                            status = dict(state.status)
                        send({"type": "status", **status})
            except (BrokenPipeError, ConnectionError, OSError):
                pass

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-neural", action="store_true")
    args = parser.parse_args()

    state = ScanState()
    loop = CameraLoop(state, args.camera, use_neural=not args.no_neural)
    loop.start()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"open http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        loop.stop_flag.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
