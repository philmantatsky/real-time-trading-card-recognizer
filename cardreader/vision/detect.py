"""Find trading cards in a frame and rectify them to a canonical view.

Cards are rigid, high-contrast rectangles, so a contour-based detector is both
faster and more reliable here than a learned detector would be -- and it costs
no GPU budget, leaving the whole card for the recognition model.

The output of ``detect_cards`` is a perspective-corrected, always-portrait
440x614 image, which is exactly what the matcher (and later the embedding
network) expects. Removing perspective here means the recognizer never has to
learn viewpoint invariance.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .. import config

# Detection runs on a frame downscaled to this width; corners are scaled back
# up so the warp still samples full-resolution pixels.
DETECT_WIDTH = 640

# A quad must cover at least this fraction of the frame to count as a card.
# Filters out logos, text blocks and background rectangles.
MIN_AREA_FRAC = 0.02
MAX_AREA_FRAC = 0.95

# How far the quad's aspect ratio may stray from a real card's 0.716.
#
# Was 0.45, which accepted anything from ratio 0.27 to 1.17 -- including a
# perfect square. That let books, shadows, monitors and other background
# rectangles win over the actual card. Measured deviation from real perspective
# is much smaller: a steeply tilted card in the test scenes reaches ~0.87, only
# 0.15 off. 0.25 keeps that headroom while rejecting squares (0.28 off).
ASPECT_TOLERANCE = 0.25

# Rectangularity: a card presented to a scanner is close to fronto-parallel,
# so its IMAGE is close to a true rectangle. The homography will map any
# convex quad onto the card frame, so shape-after-warp proves nothing --
# these gates test shape BEFORE warp.
#
# Added after a live phantom: a sliver spanning half a room (doorframe edge
# to bed, sharpest corner ~15 deg) passed every existing gate, because
# _quad_aspect averages opposite sides -- one long and one short edge mean
# out to a plausible width. Its warp then matched a card at 0.32, above the
# best real photo we have. Corner angles and per-pair side ratios catch what
# averaged aspect structurally cannot.
#
# Tolerances are deliberately loose: the steepest deliberately-tilted card in
# the regression scenes stays within 90 +/- 20 deg and side ratio 1.25.
MIN_CORNER_DEG = 60.0
MAX_CORNER_DEG = 120.0
MAX_OPPOSITE_RATIO = 1.5

# A quad with corners on the frame border is a shape CUT by the frame, not a
# card: the clipped sides are straight only because the boundary made them so.
# Live phantom: a person in an office chair, clipped top and bottom, formed a
# 0.65-ratio quad with plausible corner angles. A card that near the edge
# could not be recognized reliably anyway, so nothing real is lost.
BORDER_MARGIN_PX = 6


def _corner_angles(quad: np.ndarray) -> np.ndarray:
    """Interior angle at each corner, in degrees."""
    angles = []
    for i in range(4):
        prev_v = quad[i - 1] - quad[i]
        next_v = quad[(i + 1) % 4] - quad[i]
        cosine = np.dot(prev_v, next_v) / (
            np.linalg.norm(prev_v) * np.linalg.norm(next_v) + 1e-9)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return np.array(angles)


def _opposite_ratio(quad: np.ndarray) -> float:
    """Worst max/min length ratio across the two opposite-side pairs."""
    tl, tr, br, bl = quad
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    ratios = [max(top, bottom) / (min(top, bottom) + 1e-9),
              max(left, right) / (min(left, right) + 1e-9)]
    return float(max(ratios))


@dataclass
class CardDetection:
    """A located card: its quad in original frame coords, plus the warped crop."""

    quad: np.ndarray  # (4, 2) float32, ordered tl, tr, br, bl
    warped: np.ndarray  # (CARD_H, CARD_W, 3) uint8
    area_frac: float
    aspect: float


@dataclass
class Candidate:
    """One contour considered by the detector, and what happened to it."""

    contour: np.ndarray        # in downscaled coords
    verdict: str               # "accepted" or the reason it was rejected
    detail: str = ""
    quad: Optional[np.ndarray] = None  # downscaled coords, when one was found


@dataclass
class Diagnostics:
    """Everything the detector saw, for the debug view.

    Exists because "no card found" is useless feedback. Knowing *which* check
    failed -- too small, not a quadrilateral, wrong aspect -- points straight at
    the fix (move closer, clean the background, flatten the card).
    """

    edges: np.ndarray          # the edge mask actually used
    scale: float               # downscale factor applied to the frame
    candidates: List[Candidate]
    contour_count: int = 0


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise starting from the top-left.

    Ordering by angle around the centroid (rather than the common sum/difference
    trick) stays correct when the card is rotated far off axis.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centroid = pts.mean(axis=0)

    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles)
    ordered = pts[order]  # now clockwise in image coords (y grows downward)

    # Rotate the cycle so it starts at the corner nearest the frame's origin.
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def _quad_aspect(quad: np.ndarray) -> Tuple[float, float, float]:
    """Return (aspect, mean_width, mean_height) for an ordered quad."""
    tl, tr, br, bl = quad
    width = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
    if height < 1e-6:
        return 0.0, width, height
    return width / height, width, height


def _edge_mask(channel: np.ndarray) -> np.ndarray:
    """Edge map tuned for card borders under uneven lighting.

    NO pre-blur, deliberately. This previously ran a
    ``bilateralFilter(7, 60, 60)`` on the theory that it would smooth the
    artwork while preserving the border. Measured on real photographs of foil
    cards it does the opposite: the border is a soft, low-gradient plastic edge
    while the artwork is high-contrast, so the filter erodes exactly the edge we
    need. On four photos of a Charizard V in a toploader, the card outline was
    found in 0/4 frames with the filter and 4/4 without it, at areas matching
    the card's true size. Gaussian blur is worse still (0/4 at sigma 3).
    """
    smooth = channel

    # Auto Canny thresholds from the median: robust to overall exposure.
    median = float(np.median(smooth))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, 1.33 * median))
    edges = cv2.Canny(smooth, lower, upper)

    # Close small gaps so a border broken by glare still yields a closed contour.
    # A 3x3 close is deliberate: dilating harder also welds the card's border to
    # any nearby background edge, and the merged blob is then unrecoverable.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)


def _edge_channels(small: np.ndarray):
    """Yield (name, edge_mask) for each channel worth searching.

    SATURATION FIRST, and this is the single highest-impact choice in the
    detector. Cards are printed in saturated colour; desks, sleeves, toploaders
    and shadows are near-grey. Crucially, specular glare is *bright but
    colourless*, so it barely perturbs saturation while it destroys the
    luminance edge outright.

    Measured on 8 real photographs of sleeved and toploadered cards:

        luminance only   found the card in 3/8 (and those were fragments)
        saturation       found it in 8/8

    Luminance is still searched as well, so a deliberately desaturated card
    (black-and-white promos, heavy silver foil) on a colourful surface is not
    lost. Candidates from both are pooled and de-duplicated downstream.
    """
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    yield "saturation", _edge_mask(hsv[:, :, 1])
    yield "luma", _edge_mask(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))


# The quad must account for this share of its contour's area. A quad much larger
# than the contour it came from means the contour was not really a rectangle --
# usually the card's border welded to background clutter.
MIN_FILL = 0.80


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Reduce a contour to its best-fitting 4-gon, or None if it isn't one.

    A single fixed approxPolyDP epsilon is too brittle here: the exact value that
    yields 4 vertices depends on how ragged the detected border is, which varies
    with focus, glare and card finish. Sweeping epsilon over the convex hull
    finds the coarsest description that is still a quadrilateral.
    """
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    if peri <= 0:
        return None

    contour_area = cv2.contourArea(hull)
    if contour_area <= 0:
        return None

    candidates = []
    for eps in np.linspace(0.005, 0.10, 32):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            candidates.append(approx.reshape(4, 2).astype(np.float32))
        elif len(approx) < 4:
            break

    # minAreaRect is the fallback for a hull too rounded to ever reduce to 4
    # vertices; it is exact for an unrotated card and close for a mild tilt.
    if not candidates:
        candidates.append(cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32))

    # Prefer the quad that most tightly explains the hull's area.
    best, best_fill = None, 0.0
    for quad in candidates:
        quad_area = abs(cv2.contourArea(quad))
        if quad_area <= 0:
            continue
        fill = contour_area / quad_area
        if fill > 1.0:  # quad slightly inside the hull; score symmetrically
            fill = 1.0 / fill
        if fill > best_fill:
            best, best_fill = quad, fill

    if best is None or best_fill < MIN_FILL:
        return None
    return best


# A sleeve is 66x91mm around a 63x88mm card, so the card covers roughly 86% of
# the sleeve's area. This window brackets that while excluding the card's own
# inner artwork border, which is far smaller relative to the whole card.
NESTED_MIN_RATIO = 0.74
NESTED_MAX_RATIO = 0.97


# Mean LAB chroma required inside a quad for it to count as a card.
#
# Measured on real photographs -- shadows scored 3-9, printed cards 18-22, so 14
# sits in a wide gap. HSV *saturation* was tried first and is actively
# misleading here: S = (max-min)/max, so a dark shadow with a faint colour cast
# scores very high. On one frame the shadow measured saturation 76 against the
# card's 72.8, i.e. the wrong way round. Chroma measures real colour content and
# does not have that failure mode.
MIN_QUAD_CHROMA = 14.0


def _chroma_plane(bgr: np.ndarray) -> np.ndarray:
    """Per-pixel LAB chroma: distance from neutral grey in the a/b plane."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    return cv2.magnitude(a, b)


def _quad_chroma(chroma_plane: np.ndarray, quad: np.ndarray) -> float:
    """Mean colour content inside a quad -- how 'printed' it looks."""
    mask = np.zeros(chroma_plane.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    if not mask.any():
        return 0.0
    return float(cv2.mean(chroma_plane, mask=mask)[0])


def _is_nested(inner: np.ndarray, outer: np.ndarray) -> bool:
    """True if every corner of `inner` lies inside `outer`."""
    contour = outer.astype(np.float32).reshape(-1, 1, 2)
    return all(
        cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0
        for x, y in inner
    )


def _prefer_inner(quads: List[np.ndarray]) -> List[np.ndarray]:
    """Given card-shaped quads, swap each for a nested one when it looks sleeved.

    A sleeved card produces TWO concentric card-shaped outlines: the sleeve and
    the card inside it. Taking the outer one still "detects a card", but the crop
    then carries plastic margin and drifts from the gallery -- measured at 24/128
    pHash bits even with no glare at all, which is worse than heavy glare on a
    bare card. Preferring the inner outline recovers the actual card.
    """
    if len(quads) < 2:
        return quads

    areas = [abs(cv2.contourArea(q.astype(np.float32))) for q in quads]
    order = sorted(range(len(quads)), key=lambda i: areas[i], reverse=True)

    # Step 1: DEDUPE. Any drawn border has thickness, so its two sides yield two
    # concentric contours of almost equal area (measured 61888 vs 61450 on a
    # sleeve edge). Without collapsing those first, a pair of duplicates gets
    # mistaken for the sleeve/card pair and the real card quad is never used.
    # Containment is the wrong test for duplicates: the two sides of one drawn
    # line have identical bounding boxes and their corners interleave by a
    # fraction of a pixel, so "fully inside" fails. Near-equal area plus
    # near-coincident centres is the reliable signal.
    centres = [q.mean(axis=0) for q in quads]

    unique: List[int] = []
    for i in order:
        if areas[i] <= 0:
            continue
        duplicate = False
        for j in unique:
            if areas[i] / areas[j] <= NESTED_MAX_RATIO:
                continue
            span = float(np.sqrt(areas[j])) or 1.0
            if float(np.linalg.norm(centres[i] - centres[j])) < 0.04 * span:
                duplicate = True
                break
        if not duplicate:
            unique.append(i)

    # Step 2: pair a sleeve with the card inside it, preferring the card.
    chosen: List[np.ndarray] = []
    consumed = set()

    for oi in unique:
        if oi in consumed:
            continue
        best_inner, best_ratio = None, 0.0
        for ii in unique:
            if ii == oi or ii in consumed:
                continue
            ratio = areas[ii] / areas[oi]
            if NESTED_MIN_RATIO <= ratio <= NESTED_MAX_RATIO \
                    and _is_nested(quads[ii], quads[oi]) and ratio > best_ratio:
                best_inner, best_ratio = ii, ratio
        consumed.add(oi)
        if best_inner is not None:
            consumed.add(best_inner)
            chosen.append(quads[best_inner])
        else:
            chosen.append(quads[oi])

    return chosen


def _warp(frame: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-correct the quad to a canonical portrait card image."""
    aspect, _, _ = _quad_aspect(quad)

    # A card lying sideways gives a landscape quad. Rotating the *destination*
    # corner order re-lands it as portrait without a second warp.
    if aspect > 1.0:
        quad = np.roll(quad, -1, axis=0)

    dst = np.array(
        [[0, 0], [config.CARD_W - 1, 0],
         [config.CARD_W - 1, config.CARD_H - 1], [0, config.CARD_H - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(
        frame, matrix, (config.CARD_W, config.CARD_H), flags=cv2.INTER_LINEAR
    )


def detect_cards(frame: np.ndarray, max_cards: int = 1,
                 diagnostics: bool = False):
    """Locate up to ``max_cards`` cards in a BGR frame, largest first.

    With ``diagnostics=True`` returns ``(detections, Diagnostics)`` instead of
    just the detections, recording why every rejected contour was rejected.
    """
    if frame is None or frame.size == 0:
        empty = Diagnostics(np.zeros((1, 1), np.uint8), 1.0, [])
        return ([], empty) if diagnostics else []

    h, w = frame.shape[:2]
    scale = DETECT_WIDTH / float(w) if w > DETECT_WIDTH else 1.0
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale != 1.0 else frame

    # RETR_LIST, not RETR_EXTERNAL: a sleeved card's own outline is *inside* the
    # sleeve's, so RETR_EXTERNAL cannot see it at all. The extra inner contours
    # this returns (artwork borders, text boxes) are removed by the area and
    # aspect checks below.
    edges = _edge_mask(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    diag = Diagnostics(edges=edges, scale=scale, candidates=[],
                       contour_count=len(contours))

    if not contours:
        return ([], diag) if diagnostics else []

    frame_area = float(small.shape[0] * small.shape[1])
    results: List[CardDetection] = []

    # Card-shaped quads, gathered before picking winners, so nested
    # sleeve/card pairs can be resolved against each other.
    valid: List[np.ndarray] = []
    valid_meta: List[tuple] = []

    def note(contour, verdict, detail="", quad=None):
        if diagnostics:
            diag.candidates.append(Candidate(contour, verdict, detail, quad))

    # Two edge channels roughly double the contour count, and the quad fit is the
    # expensive step. Cap the work: anything past the largest 16 shapes is far
    # too small to be the card anyway.
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
        area = cv2.contourArea(contour)
        area_frac = area / frame_area

        if area_frac < MIN_AREA_FRAC:
            note(contour, "too small", f"{area_frac:.1%} of frame (need {MIN_AREA_FRAC:.0%})")
            continue
        if area_frac > MAX_AREA_FRAC:
            note(contour, "too large", f"{area_frac:.0%} of frame")
            continue

        approx = _quad_from_contour(contour)
        if approx is None:
            note(contour, "not a quad", "no clean 4-corner fit")
            continue

        quad = order_corners(approx)
        aspect, width, height = _quad_aspect(quad)
        if width < 20 or height < 20:
            note(contour, "too thin", f"{width:.0f}x{height:.0f}px", quad)
            continue

        # Compare against the card ratio in whichever orientation the quad is in.
        ratio = aspect if aspect <= 1.0 else 1.0 / aspect
        if abs(ratio - config.CARD_ASPECT) > ASPECT_TOLERANCE:
            note(contour, "wrong shape",
                 f"ratio {ratio:.2f}, want {config.CARD_ASPECT:.2f}", quad)
            continue

        small_h, small_w = small.shape[:2]
        m = BORDER_MARGIN_PX * scale  # margin is defined in full-res pixels
        if (quad[:, 0].min() < m or quad[:, 1].min() < m
                or quad[:, 0].max() > small_w - m or quad[:, 1].max() > small_h - m):
            note(contour, "clipped", "touches the frame border", quad)
            continue

        angles = _corner_angles(quad)
        if angles.min() < MIN_CORNER_DEG or angles.max() > MAX_CORNER_DEG:
            note(contour, "skewed",
                 f"corner {angles.min():.0f}-{angles.max():.0f} deg, "
                 f"want {MIN_CORNER_DEG:.0f}-{MAX_CORNER_DEG:.0f}", quad)
            continue
        side_ratio = _opposite_ratio(quad)
        if side_ratio > MAX_OPPOSITE_RATIO:
            note(contour, "skewed",
                 f"opposite sides differ {side_ratio:.2f}x "
                 f"(max {MAX_OPPOSITE_RATIO})", quad)
            continue

        valid.append(quad)
        valid_meta.append((contour, area_frac, ratio))

    # Resolve sleeve/card pairs, then build detections from the survivors.
    kept = _prefer_inner(valid) if valid else []
    kept_ids = {id(q) for q in kept}

    # Colour is a FILTER, size is the RANKING. Both orderings fail alone:
    #   * rank by size  -> the shadow beside the card is bigger, and wins
    #   * rank by colour -> a Charizard's artwork is more saturated than the
    #                       whole card, so it picks a patch inside the card
    # Requiring a colour floor and then taking the largest survivor gets both:
    # shadows are excluded outright, and among genuinely printed regions the
    # full card beats any patch within it.
    for quad, (contour, area_frac, ratio) in zip(valid, valid_meta):
        if id(quad) not in kept_ids:
            note(contour, "outer of pair",
                 "sleeve edge; using the card inside it", quad)
            continue
        if len(results) >= max_cards:
            note(contour, "extra", f"{area_frac:.0%} of frame", quad)
            continue

        full_quad = quad / scale if scale != 1.0 else quad
        results.append(
            CardDetection(
                quad=full_quad,
                warped=_warp(frame, full_quad),
                area_frac=area_frac,
                aspect=ratio,
            )
        )
        note(contour, "accepted", f"{area_frac:.0%} of frame, ratio {ratio:.2f}", quad)

    return (results, diag) if diagnostics else results


def detect_one(frame: np.ndarray) -> Optional[CardDetection]:
    found = detect_cards(frame, max_cards=1)
    return found[0] if found else None
