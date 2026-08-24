# Real-Time Trading Card Recognizer (Pokémon TCG)

Identify Pokémon cards from a live camera feed and surface their raw value,
PSA-graded value and population data.

## Architecture: retrieval, not classification

There are **20,479 cards** in the catalog today, and every set release adds more.
That number drives the whole design.

The intuitive approach — a CNN with one output class per card — does not survive
contact with that number. It would need labeled photographs of all 20k cards, and
every new set would force a full retrain. So instead:

```
camera frame
   -> detect      find the card's quadrilateral          (classical CV)
   -> rectify     homography to a canonical 440x614      (classical CV)
   -> embed       rectified crop -> feature vector        (TAO-trained CNN, TensorRT INT8)
   -> retrieve    nearest neighbour over the card index   (20k reference vectors)
   -> enrich      raw price, PSA value, PSA population
```

The network never learns "which card is this". It learns "what does this card
*look* like" as a vector, and identity is a nearest-neighbour lookup. Adding a new
set means embedding its images and appending to the index — **no retraining**.

Two further consequences worth stating:

- **Rectification before recognition.** Undoing perspective with a homography is
  exact and free. Making a network learn viewpoint invariance instead would waste
  both training data and model capacity on a solved geometry problem.
- **The detector stays classical.** Cards are rigid, high-contrast rectangles, so
  contour detection beats a learned detector here and leaves the entire GPU budget
  to recognition.

## Status

| Stage | State |
|---|---|
| TLS / environment fix | done |
| Catalog metadata | done — 20,479 cards, 174 sets |
| Reference art | done — 20,426 images, 3.2 GB |
| pHash index | done — 20,426 cards, builds in 72s |
| Card detection + rectification | done, 6/6 tests |
| pHash retrieval baseline | done — 95.7% / 76.3% / 37.7% top-1 |
| Raw pricing (TCGplayer/Cardmarket) | done — 96.2% coverage, median 1d old |
| Live camera app | done, verified headlessly (not yet against a physical card) |
| WSL2 + Docker + TAO | done — GPU passthrough verified |
| TAO embedding model (triplet) | superseded — 98.55% synthetic but **0% on real photos** |
| ArcFace retrain | done — **works on real photographs** |
| TensorRT INT8 export | done — 1.84 ms, 1.80x FP32, 99.70% |
| 20k-card deployment gallery | done — all 20,426 embedded |
| Live app on the neural model | done — 5.8 ms camera thread, async worker |
| PSA graded value + population | out of scope for now (needs a PSA token) |

The **pHash baseline** is intentionally the first recognizer. It makes the pipeline
runnable end-to-end before any GPU work, and it is the accuracy floor the trained
model must beat. Without a baseline, "the model works" is unfalsifiable.

## Baseline results

`python scripts/benchmark_baseline.py --trials 300 --all-severities`, over the full
20,426-card index. Each trial degrades a real reference image the way a camera
would — perspective, defocus, exposure drift, sensor noise, specular glare, JPEG —
then runs the whole pipeline: detect → rectify → retrieve.

| Severity | Card detected | Top-1 | Top-5 | rank1→rank2 gap |
|---|---|---|---|---|
| easy | 100.0% | **95.7%** | 98.0% | 26 bits |
| normal | 98.0% | **76.3%** | 79.0% | 12 bits |
| hard | 87.7% | **37.7%** | 42.7% | 2 bits |

Query latency is ~4.5 ms mean / 4.8 ms p95 against all 20k cards, so **retrieval is
not the bottleneck** — a brute-force scan is comfortably real-time and an ANN index
would be premature.

Three things this tells us, which is the point of having a baseline at all:

- **Detection is solid; recognition is the weak link.** Even at `hard`, the
  classical detector still finds 87.7% of cards while top-1 collapses to 37.7%.
  That is the empirical justification for spending the entire GPU budget on
  recognition and leaving detection classical.
- **pHash fails catastrophically, not narrowly.** Top-5 barely exceeds top-1 (42.7%
  vs 37.7% at `hard`), so when it is wrong the right card usually isn't even in the
  top five. A learned embedding should degrade far more gracefully — that is
  precisely what the TAO model needs to demonstrate.
- **The rank1→rank2 gap collapsing from 26 → 12 → 2 bits** shows the matcher losing
  its ability to discriminate at all under glare. Holofoils are the real-world
  version of this.

**Caveat, stated plainly:** the index is built from the same reference art these
trials are derived from, so this measures robustness to simulated distortion, not
generalization to new photographs of physical cards. Real numbers will be lower.
Treat the table as an upper bound.

### Baseline on the actual training data

`scripts/eval_baseline_on_dataset.py` scores pHash on the *exact* files the model
trains and evaluates on (2,000 classes, `medium` severity), rather than on
on-the-fly degradation. **This is the number to beat.**

| Gallery | Top-1 | Top-5 |
|---|---|---|
| dataset gallery (2,000 cards) | **85.0%** | 92.5% |
| full catalog (20,426 cards) | **73.2%** | 85.0% |

Two things to read from this:

- **Gallery size costs ~12 points.** Same queries, same model — shrinking the
  gallery 10x moves top-1 from 73.2% to 85.0% purely by removing distractors.
  TAO's `ml_recog` eval reports against the *dataset* gallery, so a trained model
  must be compared to **85.0%**, not 73.2%. Comparing it to the deployment number
  would manufacture a win that isn't real.
- **73.2% independently corroborates the 76.3%** from `benchmark_baseline.py` at
  `normal` severity — two separate measurement paths agreeing is a good sign
  neither is badly wrong.

## The result that matters: triplet vs ArcFace

The first model scored **98.55% on synthetic data and identified nothing at all
on real photographs** — a real Mareep did not appear in the top 50 of a
20,426-card gallery, despite a flawless crop and all 26 Mareep printings
retrieving themselves perfectly from that same gallery.

The cause was not the data, the camera, the lighting or the augmentation. It was
the **loss function**. TAO's `ml_recog` hardcodes `TripletMarginLoss`, and
triplet does not survive the scan→photo domain shift. This is independently
measured in [arXiv 2607.02090](https://arxiv.org/abs/2607.02090) on the same
task, backbone and catalogue scale:

| identification head | real-photo top-1 |
|---|---|
| triplet | 1.7% |
| **ArcFace** | **85.1%** |

Swapping the objective — same data, same ResNet-50, same pretrained weights,
same augmentation — fixed it:

| real photo (full 20,426-card gallery) | triplet | ArcFace |
|---|---|---|
| Mareep, non-holo | not in top 50 | **rank 1** |
| Charizard V, full-art holofoil | not in top 50 | **rank 1** |

`scripts/train_arcface.py` does this. `scripts/test_real_photos.py` is the
benchmark that would have caught it: real photographs, not synthetic ones.

**The lesson worth keeping:** a 98.55% that is never checked against real input
is not evidence the system works. Every accuracy claim in this README now names
the data it was measured on.

### Acceptance: score alone is not enough

On real photos the raw similarity does not separate right from wrong — a correct
match at 0.327 scores *below* a wrong one at 0.310. The margin over the
runner-up does:

| | top-1 ÷ top-2 |
|---|---|
| correct | 1.19x, 1.47x, 1.48x |
| wrong | 1.10x, 1.11x |

So `apps/live.py` requires both a low absolute floor and a clear margin. A
confident identification is one that stands apart from the alternatives, not
merely one with a high number. (Calibrated on 5 real photos — a working rule,
not a settled number.)

## Earlier results: the triplet model (superseded)

Kept because the failure is the interesting part. Fine-tuned
`nvidia/tao/retail_object_recognition` (ResNet-50 trunk + 2048-d
embedder) for 20 epochs on 2,000 classes x 12 crops.

| Round | Precision@1 |
|---|---|
| pHash baseline | 85.0% |
| 1 | 90.1% |
| 5 | 94.5% |
| 10 | 97.5% |
| 15 | 98.2% |
| **20** | **98.55%** |

**9x fewer errors than the baseline.** Curve flattens at the end, i.e. converged
rather than truncated.

### TensorRT (triplet model)

ArcFace numbers: **INT8 1.84 ms, 543 fps, 30.9 MB, 99.70% top-1** —
same pipeline, rebuilt from the new ONNX. The table below is the triplet model.

Built with `scripts/build_trt_engines.py`, INT8 calibrated on 500 real card
crops (calibrating on noise produces engines that benchmark fine and quietly
lose accuracy).

| | latency | fps | size | accuracy |
|---|---|---|---|---|
| FP32 | 3.29 ms | 304 | 122 MB | 97.80% |
| FP16 | 2.24 ms | 446 | 64 MB | 97.85% |
| **INT8** | **1.61 ms** | **623** | **31 MB** | **97.95%** |

**INT8 costs nothing measurable in accuracy** while being 2.05x faster and 4x
smaller. The +0.15pt is noise, not a gain. Modest by tensor-core standards
because TU116 has none — INT8 runs the DP4a integer path.

### Three latency traps, all measured rather than assumed

The model was never the bottleneck. Naive end-to-end latency was **58 ms** for
1.6 ms of inference:

1. **Gallery search dominated inference.** Scanning 20,426 x 2048 float32
   (167 MB) per query is memory-bandwidth bound: **7.31 ms** in numpy vs 2.05 ms
   for the network. On the GPU it is **0.49 ms**.
2. **numpy float16 is 30x SLOWER than float32** (226 ms vs 7.31 ms) — no
   vectorised fp16 kernels, so it upcasts element by element. Halving the bytes
   does not halve the time. On the GPU fp16 genuinely is faster.
3. **WSL2's localhost relay cost ~44 ms per round trip** — more than twenty
   times the model. Connecting to the WSL VM's IP directly instead of
   `127.0.0.1` bypasses it:

   | host | round-trip | transport |
   |---|---|---|
   | `127.0.0.1` | 58.3 ms | 44.2 ms |
   | WSL VM IP | **7.9 ms** | **1.8 ms** |

   The IP changes on every WSL restart, so `client.py` discovers it at connect
   time via `wsl hostname -I`.

### One CUDA context only

`scripts/trt_service.py` deliberately avoids pycuda, unlike the offline
benchmarks. Mixing pycuda (via `pycuda.autoinit`) with `torch.cuda` creates two
CUDA contexts and TensorRT then fails with:

    [TRT] [E] Error Code 1: Cuda Runtime (invalid resource handle)

The effect is silent: inference returns an untouched buffer, so every embedding
is zeros and every card "matches" at score 0.0000. Torch owns the context and
TensorRT is handed torch's own pointers and stream.

### Accept threshold

`MAX_ACCEPT_DISTANCE` in `apps/live.py` is **calibrated, not guessed**. Correct
matches cluster at a median 18-bit distance and wrong ones at 36, and the benchmark
sweeps every cutoff to find the best separator: **≤30 bits**, which the `normal` and
`hard` runs independently agree on. That keeps ~97% of correct matches while
rejecting ~88% of wrong ones. An earlier hand-picked 34 mostly admitted
confident-but-wrong identifications.

## License and third-party rights

Source code is MIT (see `LICENSE`). That covers the code and nothing else.

**No card artwork, card data, or trained weights are distributed here** -- all of
it is fetched or generated locally by the scripts. Pokémon card images are
copyright Nintendo / Creatures / GAME FREAK; card data and pricing come from
pokemontcg.io under their API terms; the model is fine-tuned from an NVIDIA NGC
checkpoint with its own license. See `LEGAL.md` before redistributing anything
built from this.

This project is unaffiliated with and unendorsed by any of them.

## Setup

```bash
python -m pip install -r requirements.txt
```

Build the catalog (~20.5k cards, then reference art), then the index:

```bash
python scripts/build_catalog.py
```

```bash
python scripts/build_index.py
```

**The catalog build is resumable — just re-run it if it fails.** pokemontcg.io
throws intermittent 500s, and an early version of this fetcher paged through the
whole 20k collection in one pass, so a single bad page at card 11,000 discarded
every card fetched up to that point. It now fetches **per set** (174 of them) and
checkpoints each to `data/catalog/by_set/<set_id>.jsonl` the moment it completes.
A failure costs one set; re-running skips everything already on disk and retries
only what is missing. Sets that fail are listed at the end of the run.

Run it. Start the recognition service in **WSL** first:

```bash
bash /home/phill/run_service.sh
```

Then, in **Windows**:

```bash
python -m cardreader.apps.live --camera 0 --show-warp
```

The app auto-discovers the service. If it is not running, the app says so and
falls back to the pHash baseline (85% instead of ~98%) rather than failing —
which is why the baseline is still maintained. Force the fallback with
`--no-neural`.

Keys: `q`/`Esc` quit, `s` save the current rectified crop, `space` freeze.

### Browser UI

```bash
python -m cardreader.apps.web --camera 0
```

Then open <http://localhost:8000>. The web app exists because of what a video
overlay cannot do: keep showing the identified card and its price after the
card leaves the frame. A committed scan stays on screen as a graded-slab-style
panel, and a session history strip keeps a running total.

Three endpoints on stdlib `http.server` -- MJPEG for the feed, Server-Sent
Events for scan commits (SSE reconnects automatically, which a raw WebSocket
does not). No web framework, no build step, no new dependencies.

Deploying it unattended surfaced the best negative dataset this project has:
an empty room. The detector's quads (a sliver spanning ceiling-to-bed, a
person clipped by the frame border) scored up to 0.59 against the gallery --
above genuine matches -- proving score thresholds cannot separate furniture
from cards. The fix is geometric, in `vision/detect.py`: corner angles
60-120 deg, opposite-side ratio <= 1.5x, and no corners on the frame border.
A card facing a scanner is nearly rectangular IN THE IMAGE; a homography can
make anything card-shaped after the fact, so shape is tested before the warp,
not after.

Verify the environment at any time:

```bash
python scripts/check_env.py
```

```bash
python tests/test_detect.py
```

### An API key is worth it

Without `POKEMONTCG_API_KEY` the catalog fetch is capped at 1000 requests/day and
is slow. Get a free key at <https://dev.pokemontcg.io/> and set it:

```bash
setx POKEMONTCG_API_KEY "your-key-here"
```

## Pricing

pokemontcg.io embeds TCGplayer (USD) and Cardmarket (EUR) price blobs inside every
card record, so raw value needs **no extra API access or credentials**. Measured
against the real catalog: **96.2% of cards priced, median snapshot age 1 day**.

Two details that matter:

- **Variant selection.** A card's holofoil and normal printings can differ by an
  order of magnitude, so `VARIANT_PRIORITY` picks the more collectible printing
  rather than whichever key happens to come first.
- **Staleness is shown, not hidden.** Snapshots carry an `updatedAt`, and while
  the median is 1 day old, the tail reaches 1252 days. A confidently displayed
  price that is three years stale is worse than one labelled `(1252d old)`.

PSA graded value and population data are **not** implemented — they need a separate
PSA API token. `Price` is shaped so a graded source can be added alongside the raw
one without reworking callers.

## Machine-specific notes

**TLS interception.** This machine runs Avast Web/Mail Shield, which MITMs TLS and
presents its own root CA. That root is trusted by Windows but absent from certifi's
bundle, so *every* Python HTTPS call fails with `CERTIFICATE_VERIFY_FAILED` — pip
included. `certs/ca-bundle.pem` is certifi's bundle plus that root; `config.py`
points `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` at it on import. Verification stays on;
we only trust a CA the machine already trusts. If Avast is ever reinstalled the
root changes and the bundle must be regenerated.

**GPU.** GTX 1660 SUPER, 6 GB, compute capability 7.5 (Turing, TU116). This chip has
**no tensor cores** — INT8 runs on the DP4a integer path instead. INT8 is still a
solid speedup over FP32, but do not expect tensor-core INT8 throughput, and FP16
offers little here. 6 GB also caps training batch size; plan on a compact backbone.

**Cameras.** Index 0 is 640x480, index 2 is 1920x1080. Use `--camera 2`.

**TAO environment is up.** WSL2 runs **Ubuntu 26.04 LTS** (not the 22.04 originally
planned — this machine's legacy `wsl.exe` only offers unversioned distro names, and
`wsl --update` does not work here). Docker Engine 29.7.2 and the NVIDIA Container
Toolkit are installed *inside* the distro, avoiding Docker Desktop entirely, and a
GPU container has been confirmed to see the 1660 SUPER.

Ubuntu 26.04 ships **Python 3.14 only**, which broke the TAO launcher twice — PEP 668,
then `distutils` removal colliding with nvidia-tao's stale `docker==4.3.1` pin. Both
are handled in `scripts/setup_tao_in_wsl.sh`; see `scripts/setup_tao_wsl.md` for why.

## What detection actually depends on

The synthetic test suite caught this and it applies directly to real use: detection
keys on **contrast between the card's border and the background**. A Pokémon card's
yellow border is normally high-contrast, but on a yellow or white desk the outer
edge can vanish and the detector locks onto the inner border edge instead, insetting
every corner by the border width and skewing the crop.

Practical fix: shoot cards against a **dark, matte, non-reflective** surface. This
is a staging problem, not something to tune the detector around.

## Layout

```
cardreader/
  config.py            paths, card geometry, CA bundle wiring
  net.py               HTTP session with retry/backoff
  catalog/fetch.py     pokemontcg.io metadata -> data/catalog/cards.jsonl
  catalog/images.py    reference art -> data/images/ (resumable, threaded)
  vision/detect.py     quad detection + homography rectification
  match/phash.py       dual perceptual hash + brute-force retrieval
  market/pricing.py    raw value from embedded TCGplayer/Cardmarket snapshots
  apps/live.py         camera loop with overlay
  apps/web.py          browser UI: MJPEG + SSE on stdlib http.server
  apps/static/         the web page (dark showcase, zero build step)
scripts/               build_catalog.py, build_index.py, check_env.py
                       refresh_prices.py (re-pull price blobs only)
                       setup_tao_wsl.md + setup_tao_in_wsl.sh (TAO environment)
tests/test_detect.py   synthetic scenes with ground-truth corners
tests/test_pricing.py  variant priority, source fallback, real-catalog coverage
certs/                 generated CA bundle (see TLS note)
data/                  catalog, images, index, captures (all generated)
```
