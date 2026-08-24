"""Background recognition worker.

Recognition costs ~8 ms round-trip. Calling it inline would still be the single
largest item in a 33 ms frame budget, and any hiccup (GPU clock ramp, a service
restart) would visibly stutter the camera preview.

So the camera thread never waits: it drops the latest rectified crop here and
reads whatever answer is ready. Only the newest crop is kept -- if recognition
is busy, older frames are discarded rather than queued, because a stale
identification is worthless and a backlog only grows.
"""

import threading
import time
from typing import Dict, List, Optional

import numpy as np

from .client import RemoteRecognizer


class RecognitionWorker:
    """Runs RemoteRecognizer on its own thread, newest-frame-wins."""

    def __init__(self, cards: List[Dict], host: Optional[str] = None,
                 port: int = 8765, reconnect_every: float = 3.0):
        self.client = RemoteRecognizer(cards, host=host, port=port)
        self.reconnect_every = reconnect_every

        self._pending: Optional[np.ndarray] = None
        self._results: List = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

        # Submissions are numbered so a result can be matched to the crop it came
        # from. Without this, a request still in flight when the card changes
        # lands afterwards and gets attributed to the NEW card -- briefly showing
        # the previous card's name and price. Results older than _valid_from are
        # discarded.
        self._seq = 0
        self._pending_seq = 0
        self._result_seq = -1
        self._valid_from = 0

        self.connected = False
        self.last_ms = 0.0
        self.round_trip_ms = 0.0
        self._last_attempt = 0.0

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- camera-thread API --------------------------------------------------
    def submit(self, warped_bgr: np.ndarray) -> None:
        """Hand over the newest crop. Never blocks."""
        with self._lock:
            self._seq += 1
            self._pending = warped_bgr
            self._pending_seq = self._seq
        self._wake.set()

    def latest(self) -> List:
        """Most recent result, or [] if it predates the last clear()."""
        with self._lock:
            if self._result_seq < self._valid_from:
                return []
            return list(self._results)

    def clear(self) -> None:
        """Drop the current answer and invalidate anything already in flight."""
        with self._lock:
            self._results = []
            self._valid_from = self._seq + 1

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2.0)
        self.client.close()

    # -- worker thread ------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            # Connect independently of whether a frame is waiting. Doing this
            # only when a crop arrives meant the app reported "service offline"
            # until the user happened to hold up a card -- indistinguishable
            # from the service actually being down.
            if not self.client.connected:
                now = time.time()
                # Retry on a timer; a failed connect costs a socket timeout and
                # would otherwise spin this thread.
                if now - self._last_attempt >= self.reconnect_every:
                    self._last_attempt = now
                    self.connected = self.client.connect()

            self._wake.wait(timeout=0.5)
            self._wake.clear()
            if self._stop.is_set():
                break

            with self._lock:
                frame = self._pending
                seq = self._pending_seq
                self._pending = None
            if frame is None or not self.client.connected:
                continue

            t0 = time.perf_counter()
            results = self.client.identify(frame, top_k=5)
            elapsed = (time.perf_counter() - t0) * 1000.0

            self.connected = self.client.connected
            with self._lock:
                # Drop the answer if the crop it came from was invalidated while
                # we were waiting on it.
                if results and seq >= self._valid_from:
                    self._results = results
                    self._result_seq = seq
                    self.last_ms = self.client.last_ms
                    self.round_trip_ms = elapsed
