"""Turn clean reference art into camera-like training crops.

The model is trained on **rectified crops**, not on cards sitting in a scene,
because by the time the recognizer runs, `vision/detect.py` has already removed
perspective. Training on full scenes would waste capacity re-learning geometry
that a homography solves exactly.

The important subtlety is that rectification is *not* perfect. The detector's
corners carry error (0.5-1.3 px on synthetic scenes, more on real glare and soft
focus), so a crop handed to the model at run time is slightly rotated, shifted
and keystoned relative to the ideal. Training only on perfectly rectified art
would therefore leave a train/serve gap.

So augmentation happens in two stages:

1. **Residual geometry** -- small perspective/rotation/scale/shift jitter that
   simulates *detector error*, not camera pose.
2. **Photometry** -- exposure, colour, glare, blur, noise, JPEG.

Specular glare is modelled explicitly because it is the dominant real-world
failure: the pHash baseline's rank1->rank2 margin collapses from 26 bits to 2
under glare, which is exactly what a learned embedding needs to fix.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# Backbone input. Card art is 0.716 aspect and gets squashed to square here;
# that is fine *provided inference does the same thing*, which is why both paths
# go through `preprocess()` below rather than resizing independently.
INPUT_SIZE = (224, 224)

SEVERITY: Dict[str, Dict] = {
    # Geometry is expressed as a fraction of card size; photometry in 0..1.
    "light": dict(
        warp=0.015, rot=2.0, scale=(0.97, 1.03), shift=0.012,
        gain=0.12, gamma=0.12, temp=0.05, sat=(0.90, 1.10),
        glare=0.20, glare_p=0.3, vignette=0.10,
        defocus=1.0, motion=0, noise=4, jpeg=(88, 98),
    ),
    "medium": dict(
        warp=0.030, rot=4.0, scale=(0.94, 1.06), shift=0.025,
        gain=0.25, gamma=0.22, temp=0.10, sat=(0.80, 1.20),
        glare=0.40, glare_p=0.5, vignette=0.20,
        defocus=2.0, motion=5, noise=9, jpeg=(72, 94),
    ),
    "heavy": dict(
        warp=0.055, rot=7.0, scale=(0.90, 1.10), shift=0.040,
        gain=0.38, gamma=0.32, temp=0.16, sat=(0.70, 1.30),
        glare=0.60, glare_p=0.7, vignette=0.30,
        defocus=3.5, motion=9, noise=15, jpeg=(58, 88),
    ),
}


def preprocess(card_bgr: np.ndarray, size: Tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Canonical crop -> backbone input. Used by BOTH training and inference.

    Keeping this in one place is what guarantees the train/serve preprocessing
    match; a silent mismatch here would quietly wreck retrieval accuracy.
    """
    return cv2.resize(card_bgr, size, interpolation=cv2.INTER_AREA)


def _residual_geometry(img: np.ndarray, rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    """Simulate imperfect rectification: small warp + rotate + scale + shift."""
    h, w = img.shape[:2]

    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    jitter = rng.uniform(-cfg["warp"], cfg["warp"], (4, 2)).astype(np.float32)
    dst = src + jitter * np.array([w, h], np.float32)

    warped = cv2.warpPerspective(
        img, cv2.getPerspectiveTransform(src, dst), (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )

    angle = rng.uniform(-cfg["rot"], cfg["rot"])
    scale = rng.uniform(*cfg["scale"])
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    matrix[0, 2] += rng.uniform(-cfg["shift"], cfg["shift"]) * w
    matrix[1, 2] += rng.uniform(-cfg["shift"], cfg["shift"]) * h

    return cv2.warpAffine(warped, matrix, (w, h),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _glare(img: np.ndarray, rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    """Soft specular highlight -- the holofoil failure mode."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)

    for _ in range(int(rng.integers(1, 3))):
        centre = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        axes = (int(w * rng.uniform(0.12, 0.50)), int(h * rng.uniform(0.08, 0.35)))
        cv2.ellipse(mask, centre, axes, rng.uniform(0, 180), 0, 360, 1.0, -1)

    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=w * rng.uniform(0.04, 0.10))
    strength = rng.uniform(0.25, 1.0) * cfg["glare"]
    return np.clip(img.astype(np.float32) + mask[:, :, None] * strength * 255.0, 0, 255)


def _vignette(img: np.ndarray, rng: np.random.Generator, cfg: Dict) -> np.ndarray:
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    radius = np.sqrt(((xs - cx) / cx) ** 2 + ((ys - cy) / cy) ** 2)
    amount = rng.uniform(0, cfg["vignette"])
    return img.astype(np.float32) * (1.0 - amount * np.clip(radius / 1.414, 0, 1))[:, :, None]


def _motion_blur(img: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """Directional blur -- a hand-held card is rarely perfectly still."""
    if size < 3:
        return img
    size = int(size) | 1  # kernels must be odd
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5),
                                  rng.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (size, size))
    total = kernel.sum()
    if total <= 0:
        return img
    return cv2.filter2D(img, -1, kernel / total)


def augment(card_bgr: np.ndarray, rng: np.random.Generator,
            severity: str = "medium") -> np.ndarray:
    """One camera-like training sample from a clean rectified card image."""
    cfg = SEVERITY[severity]

    out = _residual_geometry(card_bgr, rng, cfg)

    # --- photometry -------------------------------------------------------
    out = out.astype(np.float32)

    gain = 1.0 + rng.uniform(-cfg["gain"], cfg["gain"])
    bias = rng.uniform(-cfg["gain"], cfg["gain"]) * 70.0
    out = out * gain + bias

    # Colour temperature: warm/cool the red and blue channels in opposition.
    temp = rng.uniform(-cfg["temp"], cfg["temp"])
    out[:, :, 2] *= (1.0 + temp)   # R
    out[:, :, 0] *= (1.0 - temp)   # B

    out = np.clip(out, 0, 255)

    if rng.random() < cfg["glare_p"]:
        out = _glare(out, rng, cfg)

    out = _vignette(out, rng, cfg)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Saturation, in HSV.
    sat = rng.uniform(*cfg["sat"])
    if abs(sat - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Gamma.
    gamma = 1.0 + rng.uniform(-cfg["gamma"], cfg["gamma"])
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255).astype(np.uint8)
    out = cv2.LUT(out, lut)

    # --- blur, noise, compression ----------------------------------------
    if cfg["defocus"] > 0 and rng.random() < 0.7:
        sigma = rng.uniform(0.3, cfg["defocus"])
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

    if cfg["motion"] >= 3 and rng.random() < 0.35:
        out = _motion_blur(out, rng, rng.integers(3, cfg["motion"] + 1))

    if cfg["noise"] > 0:
        out = np.clip(out.astype(np.float32)
                      + rng.normal(0, rng.uniform(1, cfg["noise"]), out.shape),
                      0, 255).astype(np.uint8)

    lo, hi = cfg["jpeg"]
    ok, buf = cv2.imencode(".jpg", out,
                           [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(lo, hi + 1))])
    if ok:
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return out


def make_sample(card_bgr: np.ndarray, rng: np.random.Generator,
                severity: str = "medium",
                size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Augment, then apply the same preprocessing inference will use."""
    return preprocess(augment(card_bgr, rng, severity), size or INPUT_SIZE)
