"""Windows-side client for the TensorRT recognition service.

The service lives in WSL because that is where TensorRT runs; Windows keeps the
camera.

**Prefer the WSL VM's IP, but verify it.** WSL2 forwards localhost, but its
relay adds ~44 ms per round trip -- more than twenty times the cost of the model
itself. Going straight to the VM's IP bypasses that. Measured here:

    127.0.0.1        round-trip 58.3 ms   transport 44.2 ms
    172.31.63.222    round-trip  7.9 ms   transport  1.8 ms

The VM's IP is not dependable, though. It changes whenever WSL restarts, and it
has been seen to *accept* connections while every request then times out, with
localhost still working perfectly. So `connect()` performs a real round trip
against each candidate and keeps the first that genuinely answers, rather than
trusting a successful TCP connect.

Everything here degrades gracefully: if the service is not running, the live app
falls back to the pHash matcher rather than failing. That fallback is the reason
the baseline was worth keeping around.
"""

import json
import socket
import struct
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np

INPUT_SIZE = 224
HEADER = struct.Struct(">I")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def discover_wsl_hosts() -> List[str]:
    """WSL VM addresses, best first; localhost last as a fallback."""
    hosts: List[str] = []
    try:
        out = subprocess.run(
            ["wsl", "hostname", "-I"],
            capture_output=True, text=True, timeout=10,
        )
        for token in out.stdout.replace("\x00", "").split():
            # Skip docker's bridge (172.17.x) -- it is not reachable from Windows.
            if token.count(".") == 3 and not token.startswith("172.17."):
                hosts.append(token)
    except (OSError, subprocess.SubprocessError):
        pass
    hosts.append(DEFAULT_HOST)
    return hosts


@dataclass
class NeuralMatch:
    card: Dict
    score: float          # cosine similarity, 0..1
    confidence: float     # alias so callers can treat it like a pHash Match


class RemoteRecognizer:
    """Talks to the WSL recognition service over a persistent TCP connection."""

    def __init__(self, cards: List[Dict], host: Optional[str] = None,
                 port: int = DEFAULT_PORT, timeout: float = 3.0):
        # host=None means auto-discover the WSL IP (strongly preferred; see the
        # module docstring for why localhost costs ~44 ms per call).
        self.host = host
        self.port, self.timeout = port, timeout
        # Short timeout while probing candidates so a dead host is abandoned
        # quickly instead of stalling startup for the full request timeout.
        self.probe_timeout = min(timeout, 1.5)
        self.by_id = {c["id"]: c for c in cards}
        self.sock: Optional[socket.socket] = None
        self.last_ms = 0.0
        # Non-empty when the service is unreachable or erroring. Without this a
        # dropped connection looked exactly like "no card matched".
        self.last_error = ""

    # -- connection ---------------------------------------------------------
    def connect(self) -> bool:
        """Connect to the first host that actually ANSWERS, not merely accepts.

        A plain TCP connect is not proof of a working route. The WSL VM's IP can
        start accepting connections while requests then hang -- observed after a
        WSL network reset, where 172.31.x accepted and timed out on every
        request while 127.0.0.1 worked fine. Each candidate is therefore
        verified with a real round trip before being kept.
        """
        self.close()
        candidates = [self.host] if self.host else discover_wsl_hosts()

        for host in candidates:
            try:
                sock = socket.create_connection((host, self.port), self.probe_timeout)
            except OSError:
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.probe_timeout)
            self.sock = sock
            self.host = host

            if self._handshake():
                sock.settimeout(self.timeout)
                self.last_error = ""
                return True

            # Accepted but unusable -- try the next candidate.
            self.last_error = f"{host} accepted but did not answer"
            self.close()

        self.sock = None
        self.last_error = self.last_error or "no reachable recognition service"
        return False

    def _handshake(self) -> bool:
        """One real request, to prove the route works end to end."""
        probe = np.full((INPUT_SIZE, INPUT_SIZE, 3), 127, np.uint8)
        ok, buf = cv2.imencode(".jpg", probe, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return False
        try:
            self.sock.sendall(HEADER.pack(len(buf)) + buf.tobytes())
            head = self._recv_exactly(HEADER.size)
            if head is None:
                return False
            (length,) = HEADER.unpack(head)
            if length == 0:
                return True  # answered, just declined this input
            return self._recv_exactly(length) is not None
        except OSError:
            return False

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    @property
    def connected(self) -> bool:
        return self.sock is not None

    # -- inference ----------------------------------------------------------
    def _recv_exactly(self, n: int) -> Optional[bytes]:
        chunks, got = [], 0
        while got < n:
            chunk = self.sock.recv(min(65536, n - got))
            if not chunk:
                return None
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def identify(self, warped_bgr: np.ndarray, top_k: int = 5) -> List[NeuralMatch]:
        """Identify a rectified card crop. Returns [] if the service is down."""
        if self.sock is None and not self.connect():
            return []

        if warped_bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
            # INTER_AREA matches how the gallery was built; a different filter
            # here would shift embeddings relative to the gallery.
            warped_bgr = cv2.resize(warped_bgr, (INPUT_SIZE, INPUT_SIZE),
                                    interpolation=cv2.INTER_AREA)

        # JPEG rather than raw pixels: 150 KB -> ~12 KB. WSL2's localhost relay,
        # not the model, dominates the round trip at raw size. Quality 92 is
        # visually lossless at 224x224 and the model is trained on JPEG-degraded
        # crops anyway, so this costs no accuracy.
        ok, buf = cv2.imencode(".jpg", warped_bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, 92])
        payload = buf.tobytes() if ok else np.ascontiguousarray(
            warped_bgr, dtype=np.uint8).tobytes()

        try:
            self.sock.sendall(HEADER.pack(len(payload)) + payload)
            head = self._recv_exactly(HEADER.size)
            if head is None:
                self.last_error = "connection closed by service"
                self.close()
                return []
            (length,) = HEADER.unpack(head)
            if length == 0:
                return []
            body = self._recv_exactly(length)
            if body is None:
                self.last_error = "truncated response"
                self.close()
                return []
        except OSError as exc:
            # Record WHY. An empty result from a dead socket is otherwise
            # indistinguishable from a genuine "no card matched", which made a
            # broken network route look like a broken model.
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.close()
            return []

        payload = json.loads(body.decode("utf-8"))
        self.last_ms = payload.get("ms", 0.0)

        matches = []
        for row in payload.get("results", [])[:top_k]:
            card = self.by_id.get(row["card_id"])
            if card is None:
                continue  # gallery has a card the local catalog does not
            score = float(row["score"])
            matches.append(NeuralMatch(card=card, score=score, confidence=score))
        return matches
