"""Recognition service: holds the INT8 engine + 20k gallery, answers over TCP.

Why a service at all: the camera is on Windows, but TensorRT only runs in WSL.
Putting a USB camera into WSL needs kernel-level USB passthrough, which is far
more fragile than a socket. So Windows keeps the camera, detection and
rectification, and ships the rectified crop here for identification.

IMPORTANT -- one CUDA context only.
This file deliberately does NOT use pycuda, unlike the offline benchmark
scripts. Mixing pycuda (which the benchmark's Embedder pulls in via
pycuda.autoinit) with torch.cuda creates two CUDA contexts in one process, and
TensorRT then fails with:

    [TRT] [E] Error Code 1: Cuda Runtime (invalid resource handle)

The failure is silent in effect -- inference returns an untouched output buffer,
so every embedding comes back as zeros and every card "matches" at score 0.0000.
Torch owns the context here and TensorRT is handed torch's own device pointers
and stream, which also keeps the embedding on the GPU for the gallery search.

Protocol (deliberately dumb, no dependencies on either side):
    request  : 4-byte big-endian length, then that many bytes -- either raw
               224*224*3 uint8 BGR pixels, or a JPEG (auto-detected by length)
    response : 4-byte big-endian length, then UTF-8 JSON
               {"results": [{"card_id": str, "score": float}, ...], "ms": float}

    python scripts/trt_service.py --port 8765
"""

import argparse
import json
import os
import socket
import struct
import threading
import time

import cv2
import numpy as np
import tensorrt as trt
import torch

LOGGER = trt.Logger(trt.Logger.WARNING)
HEADER = struct.Struct(">I")

# Drop a client that sends nothing for this long, so a crashed or
# suspended app cannot occupy a connection indefinitely.
CLIENT_IDLE_TIMEOUT = 300.0

INPUT_SIZE = 224
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
PIXEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def recv_exactly(conn, n):
    chunks, got = [], 0
    while got < n:
        chunk = conn.recv(min(65536, n - got))
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class TorchTRTEmbedder:
    """TensorRT engine driven entirely through torch's CUDA context."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(LOGGER)
        with open(engine_path, "rb") as fh:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        self.context = self.engine.create_execution_context()

        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))

        # Torch-owned device buffers; TensorRT writes straight into them.
        self.d_in = torch.empty(in_shape, dtype=torch.float32, device="cuda")
        self.d_out = torch.empty(self.out_shape, dtype=torch.float32, device="cuda")
        self.context.set_tensor_address(self.in_name, self.d_in.data_ptr())
        self.context.set_tensor_address(self.out_name, self.d_out.data_ptr())

    def embed(self, chw: np.ndarray) -> torch.Tensor:
        """Returns the embedding as a CUDA tensor -- no GPU->CPU round trip."""
        self.d_in.copy_(torch.from_numpy(chw).unsqueeze(0))
        stream = torch.cuda.current_stream()
        self.context.execute_async_v3(stream_handle=stream.cuda_stream)
        stream.synchronize()
        return self.d_out[0]


class Recognizer:
    """Embeds a crop and searches the gallery, both on the GPU.

    The gallery search being on the GPU is measured, not assumed: scanning
    20,426 x 2048 float32 (167 MB) per query is memory-bandwidth bound and costs
    7.31 ms in numpy versus 2.05 ms for the actual INT8 inference. On the GPU the
    same search is 0.5 ms.

    numpy float16 is a trap here -- 226 ms, ~30x SLOWER than float32, because
    numpy lacks vectorised fp16 kernels. On the GPU fp16 genuinely is faster.
    """

    def __init__(self, engine_path, gallery_path):
        self.embedder = TorchTRTEmbedder(engine_path)

        blob = np.load(gallery_path, allow_pickle=True)
        gallery = np.ascontiguousarray(blob["embeddings"], dtype=np.float32)
        self.card_ids = list(blob["card_ids"])
        self.gallery = torch.from_numpy(gallery).cuda().half()

        print(f"gallery: {gallery.shape[0]:,} cards x {gallery.shape[1]}d "
              f"on GPU (fp16, {self.gallery.element_size() * self.gallery.nelement() / 1e6:.0f} MB)")

    def identify(self, bgr, top_k=5):
        # BGR -> RGB, normalise, CHW. Must mirror build_gallery_trt.py exactly;
        # a mismatch here silently misaligns queries against the gallery.
        rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
        rgb = (rgb - PIXEL_MEAN) / PIXEL_STD
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))

        vec = self.embedder.embed(chw)
        vec = vec / (vec.norm() + 1e-12)

        # Gallery rows are L2-normalised, so a dot product is cosine similarity.
        sims = torch.mv(self.gallery, vec.half())
        scores, idx = torch.topk(sims, top_k)
        scores = scores.float().cpu().numpy()
        idx = idx.cpu().numpy()
        return [{"card_id": self.card_ids[i], "score": float(s)}
                for i, s in zip(idx, scores)]


def serve(recognizer, host, port, top_k):
    """Accept clients concurrently; serialise the GPU work behind a lock.

    This was originally a single-threaded accept loop that handled one client to
    completion before accepting the next. That is a trap: any client which
    connects and does not disconnect cleanly blocks the service forever. New
    connections still land in the TCP backlog, so the client's connect()
    SUCCEEDS and every request then times out -- which looks exactly like a
    broken model or a network fault rather than a stuck server.

    One thread per connection fixes the blocking; a lock around inference keeps
    a single CUDA context serialised, which is what TensorRT wants anyway.
    """
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(16)
    print(f"listening on {host}:{port}", flush=True)

    raw_size = INPUT_SIZE * INPUT_SIZE * 3
    gpu_lock = threading.Lock()

    def handle(conn, addr):
        # Idle clients get dropped rather than holding a slot indefinitely.
        conn.settimeout(CLIENT_IDLE_TIMEOUT)
        try:
            while True:
                head = recv_exactly(conn, HEADER.size)
                if head is None:
                    break
                (length,) = HEADER.unpack(head)
                if length == 0 or length > (8 << 20):
                    conn.sendall(HEADER.pack(0))
                    continue
                payload = recv_exactly(conn, length)
                if payload is None:
                    break

                t0 = time.perf_counter()
                # Raw pixels at exactly raw_size, otherwise JPEG. JPEG is ~12x
                # smaller, which matters because WSL2's localhost relay
                # dominates the round trip at 150 KB per frame.
                if length == raw_size:
                    bgr = np.frombuffer(payload, dtype=np.uint8).reshape(
                        INPUT_SIZE, INPUT_SIZE, 3)
                else:
                    bgr = cv2.imdecode(
                        np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        conn.sendall(HEADER.pack(0))
                        continue
                    if bgr.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
                        bgr = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE),
                                         interpolation=cv2.INTER_AREA)

                with gpu_lock:
                    results = recognizer.identify(bgr, top_k)
                body = json.dumps({
                    "results": results,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }).encode("utf-8")
                conn.sendall(HEADER.pack(len(body)) + body)
        except (ConnectionResetError, BrokenPipeError, socket.timeout, OSError):
            pass
        finally:
            conn.close()
            print(f"client disconnected: {addr}", flush=True)

    while True:
        conn, addr = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"client connected: {addr}", flush=True)
        threading.Thread(target=handle, args=(conn, addr), daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="/results/trt/card_embedder_int8.engine")
    parser.add_argument("--gallery", default="/results/gallery/gallery_int8.npz")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    for path in (args.engine, args.gallery):
        if not os.path.exists(path):
            print(f"missing: {path}")
            return 1

    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}  "
          f"tensorrt {trt.__version__}")
    recognizer = Recognizer(args.engine, args.gallery)

    if args.selftest:
        import glob
        for sample in sorted(glob.glob("/cards/small/*/*.png"))[:3]:
            buf = np.fromfile(sample, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            img = cv2.resize(img, (440, 614), interpolation=cv2.INTER_AREA)
            img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)

            t0 = time.perf_counter()
            out = recognizer.identify(img, top_k=3)
            ms = (time.perf_counter() - t0) * 1000.0

            print(f"\n{os.path.basename(sample)}  ({ms:.2f} ms)")
            for r in out:
                print(f"  {r['card_id']:<18} {r['score']:.4f}")
        return 0

    serve(recognizer, args.host, args.port, args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
