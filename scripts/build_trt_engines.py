"""Build and benchmark TensorRT engines (FP32 / FP16 / INT8) from the ONNX model.

Runs INSIDE the TAO container, which already ships TensorRT 8.6.3 and pycuda --
no separate tao-deploy container needed.

INT8 is the point of the exercise, and it only works if calibration sees *real*
data. TensorRT picks per-tensor quantisation scales by observing activations on
a sample set; calibrating on random noise produces plausible-looking engines
that quietly lose accuracy. So the calibrator below streams genuine rectified
card crops through the identical preprocessing used at training time.

Note on this GPU: the GTX 1660 SUPER is Turing TU116 and has **no tensor cores**,
so INT8 runs on the DP4a integer path and FP16 has little headroom over FP32.
Expect a real but modest INT8 win, not the 3-4x seen on tensor-core parts.

    python scripts/build_trt_engines.py --precision all
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np
import tensorrt as trt

import pycuda.autoinit  # noqa: F401  (initialises the CUDA context)
import pycuda.driver as cuda

LOGGER = trt.Logger(trt.Logger.WARNING)

# Must match dataset.pixel_mean / pixel_std in specs/ml_recog_train.yaml. A
# mismatch here silently degrades every embedding.
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
PIXEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 224


def preprocess(path: str) -> np.ndarray:
    """Load an image the way the trained model expects: RGB, normalised, CHW."""
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"unreadable: {path}")
    if img.shape[:2] != (INPUT_SIZE, INPUT_SIZE):
        img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    # OpenCV is BGR; training used PIL, which is RGB. Getting this backwards is
    # an easy, silent accuracy killer.
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - PIXEL_MEAN) / PIXEL_STD
    return np.ascontiguousarray(img.transpose(2, 0, 1))


class CardCalibrator(trt.IInt8EntropyCalibrator2):
    """Feeds real card crops to TensorRT's INT8 calibration."""

    def __init__(self, image_paths, cache_file, batch_size=1):
        super().__init__()
        self.paths = image_paths
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.index = 0
        self.device_input = cuda.mem_alloc(
            batch_size * 3 * INPUT_SIZE * INPUT_SIZE * np.float32().itemsize
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.index + self.batch_size > len(self.paths):
            return None
        batch = np.stack([
            preprocess(p)
            for p in self.paths[self.index:self.index + self.batch_size]
        ])
        self.index += self.batch_size
        if self.index % (self.batch_size * 100) == 0:
            print(f"    calibrated {self.index}/{len(self.paths)}", flush=True)
        cuda.memcpy_htod(self.device_input, np.ascontiguousarray(batch, dtype=np.float32))
        return [int(self.device_input)]

    def read_calibration_cache(self):
        # Reusing the cache makes rebuilds seconds instead of minutes.
        if os.path.exists(self.cache_file):
            print(f"    reusing calibration cache {self.cache_file}")
            with open(self.cache_file, "rb") as fh:
                return fh.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as fh:
            fh.write(cache)


def build_engine(onnx_path, out_path, precision, calib_paths=None, workspace_gb=2):
    builder = trt.Builder(LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, LOGGER)

    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            for i in range(parser.num_errors):
                print("  ONNX parse error:", parser.get_error(i))
            raise RuntimeError("failed to parse ONNX")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    calibrator = None
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("  [warn] platform reports no fast FP16")
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if not builder.platform_has_fast_int8:
            print("  [warn] platform reports no fast INT8")
        config.set_flag(trt.BuilderFlag.INT8)
        # FP16 stays enabled as a fallback for layers TensorRT declines to
        # quantise; without it those layers drop all the way back to FP32.
        config.set_flag(trt.BuilderFlag.FP16)
        cache = os.path.join(os.path.dirname(out_path), "int8_calibration.cache")
        calibrator = CardCalibrator(calib_paths, cache)
        config.int8_calibrator = calibrator

    print(f"  building {precision} engine ...", flush=True)
    started = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"engine build failed for {precision}")

    with open(out_path, "wb") as fh:
        fh.write(serialized)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  built in {time.time() - started:.1f}s -> {out_path} ({size_mb:.1f} MB)")
    return out_path


def benchmark(engine_path, iterations=200, warmup=30):
    runtime = trt.Runtime(LOGGER)
    with open(engine_path, "rb") as fh:
        engine = runtime.deserialize_cuda_engine(fh.read())
    context = engine.create_execution_context()

    in_name = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)
    in_shape = tuple(engine.get_tensor_shape(in_name))
    out_shape = tuple(engine.get_tensor_shape(out_name))

    h_in = np.random.rand(*in_shape).astype(np.float32)
    h_out = np.empty(out_shape, dtype=np.float32)
    d_in = cuda.mem_alloc(h_in.nbytes)
    d_out = cuda.mem_alloc(h_out.nbytes)
    stream = cuda.Stream()

    context.set_tensor_address(in_name, int(d_in))
    context.set_tensor_address(out_name, int(d_out))

    def once():
        cuda.memcpy_htod_async(d_in, h_in, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_out, d_out, stream)
        stream.synchronize()

    for _ in range(warmup):
        once()

    times = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        once()
        times.append((time.perf_counter() - t0) * 1000.0)

    times = np.array(times)
    return {
        "mean_ms": float(times.mean()),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000.0 / times.mean()),
        "out_shape": out_shape,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", default="/results/export/card_embedder.onnx")
    parser.add_argument("--outdir", default="/results/trt")
    parser.add_argument("--calib-dir", default="/data/train")
    parser.add_argument("--calib-images", type=int, default=500)
    parser.add_argument("--precision", default="all",
                        choices=("all", "fp32", "fp16", "int8"))
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f"TensorRT {trt.__version__}")

    calib_paths = sorted(glob.glob(os.path.join(args.calib_dir, "*", "*.jpg")))
    # Spread the calibration sample across classes rather than taking the first
    # N files, which would all come from a handful of cards.
    if len(calib_paths) > args.calib_images:
        step = len(calib_paths) // args.calib_images
        calib_paths = calib_paths[::step][:args.calib_images]
    print(f"calibration images: {len(calib_paths)}")

    precisions = ["fp32", "fp16", "int8"] if args.precision == "all" else [args.precision]
    results = {}

    for precision in precisions:
        print(f"\n=== {precision.upper()} ===")
        out = os.path.join(args.outdir, f"card_embedder_{precision}.engine")
        try:
            build_engine(args.onnx, out, precision,
                         calib_paths if precision == "int8" else None)
            results[precision] = benchmark(out)
        except Exception as exc:  # noqa: BLE001 - keep going to the next precision
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            results[precision] = None

    print("\n" + "=" * 58)
    print(f"{'precision':<10} {'mean ms':>9} {'p95 ms':>9} {'fps':>8} {'size MB':>9}")
    print("-" * 58)
    base = results.get("fp32")
    for precision in precisions:
        r = results.get(precision)
        if r is None:
            print(f"{precision:<10} {'FAILED':>9}")
            continue
        path = os.path.join(args.outdir, f"card_embedder_{precision}.engine")
        size = os.path.getsize(path) / 1e6
        line = (f"{precision:<10} {r['mean_ms']:>9.2f} {r['p95_ms']:>9.2f} "
                f"{r['fps']:>8.1f} {size:>9.1f}")
        if base and precision != "fp32":
            line += f"   {base['mean_ms'] / r['mean_ms']:.2f}x vs fp32"
        print(line)
    print("=" * 58)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
