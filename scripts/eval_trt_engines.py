"""Measure retrieval accuracy of each TensorRT engine.

Speed without accuracy is meaningless: INT8 quantisation can quietly damage an
embedding space, and the damage does not show up in a latency benchmark. This
reproduces the real task -- embed the clean gallery, embed the degraded queries,
nearest-neighbour match -- once per engine, so FP32/FP16/INT8 can be compared on
the same footing as the PyTorch model and the pHash baseline.

Runs inside the TAO container.

    python scripts/eval_trt_engines.py
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import tensorrt as trt

import pycuda.autoinit  # noqa: F401
import pycuda.driver as cuda

from build_trt_engines import preprocess  # identical preprocessing, on purpose

LOGGER = trt.Logger(trt.Logger.ERROR)


class Embedder:
    """Minimal single-image TensorRT runner."""

    def __init__(self, engine_path):
        runtime = trt.Runtime(LOGGER)
        with open(engine_path, "rb") as fh:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        self.context = self.engine.create_execution_context()

        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.in_shape = tuple(self.engine.get_tensor_shape(self.in_name))
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out_name))

        self.h_in = np.empty(self.in_shape, dtype=np.float32)
        self.h_out = np.empty(self.out_shape, dtype=np.float32)
        self.d_in = cuda.mem_alloc(self.h_in.nbytes)
        self.d_out = cuda.mem_alloc(self.h_out.nbytes)
        self.stream = cuda.Stream()
        self.context.set_tensor_address(self.in_name, int(self.d_in))
        self.context.set_tensor_address(self.out_name, int(self.d_out))

    def embed(self, chw: np.ndarray) -> np.ndarray:
        np.copyto(self.h_in[0], chw)
        cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
        self.stream.synchronize()
        return self.h_out[0].copy()


def collect(split_dir):
    """(class_id, path) for every image, sorted for determinism."""
    items = []
    for class_dir in sorted(glob.glob(os.path.join(split_dir, "*"))):
        if os.path.isdir(class_dir):
            for path in sorted(glob.glob(os.path.join(class_dir, "*.jpg"))):
                items.append((os.path.basename(class_dir), path))
    return items


def embed_all(embedder, items, label):
    vecs, ids = [], []
    started = time.time()
    for i, (class_id, path) in enumerate(items):
        vecs.append(embedder.embed(preprocess(path)))
        ids.append(class_id)
        if (i + 1) % 2000 == 0:
            print(f"    {label}: {i + 1}/{len(items)}", flush=True)
    arr = np.vstack(vecs).astype(np.float32)
    # L2-normalise so a dot product is cosine similarity.
    arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    print(f"    {label}: {len(items)} in {time.time() - started:.1f}s")
    return arr, np.array(ids)


def evaluate(engine_path, ref_items, query_items):
    embedder = Embedder(engine_path)
    gallery, gallery_ids = embed_all(embedder, ref_items, "gallery")
    queries, query_ids = embed_all(embedder, query_items, "queries")

    top1 = top5 = 0
    # Chunked so the similarity matrix never blows up memory.
    for start in range(0, len(queries), 512):
        chunk = queries[start:start + 512]
        sims = chunk @ gallery.T
        order = np.argsort(-sims, axis=1)[:, :5]
        for row, idx in enumerate(order):
            truth = query_ids[start + row]
            hits = gallery_ids[idx]
            if hits[0] == truth:
                top1 += 1
            if truth in hits:
                top5 += 1

    n = len(queries)
    return {"top1": top1 / n, "top5": top5 / n, "n": n, "gallery": len(gallery)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", default="/results/trt")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--limit-queries", type=int, default=2000)
    args = parser.parse_args()

    ref_items = collect(os.path.join(args.data, "reference"))
    query_items = collect(os.path.join(args.data, "query"))
    if args.limit_queries and len(query_items) > args.limit_queries:
        step = len(query_items) // args.limit_queries
        query_items = query_items[::step][:args.limit_queries]

    print(f"gallery: {len(ref_items)} images / queries: {len(query_items)}")

    results = {}
    for precision in ("fp32", "fp16", "int8"):
        path = os.path.join(args.engine_dir, f"card_embedder_{precision}.engine")
        if not os.path.exists(path):
            print(f"\n{precision}: engine missing, skipping")
            continue
        print(f"\n=== {precision.upper()} ===")
        results[precision] = evaluate(path, ref_items, query_items)

    print("\n" + "=" * 56)
    print(f"{'precision':<10} {'top-1':>9} {'top-5':>9}   {'vs fp32':>10}")
    print("-" * 56)
    base = results.get("fp32")
    for precision, r in results.items():
        line = f"{precision:<10} {100 * r['top1']:>8.2f}% {100 * r['top5']:>8.2f}%"
        if base and precision != "fp32":
            delta = 100 * (r["top1"] - base["top1"])
            line += f"   {delta:>+9.2f}pt"
        print(line)
    print("=" * 56)

    out = os.path.join(args.engine_dir, "accuracy.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
