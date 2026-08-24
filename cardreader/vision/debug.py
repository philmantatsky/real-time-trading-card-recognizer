"""Render detector diagnostics into a viewable panel.

Answers "why didn't it see my card?" directly, instead of leaving you to guess
between lighting, background, distance and focus.

Colour code:
    green   accepted -- this became a card
    red     too small     (move closer / fill more of the frame)
    orange  not a quad    (edge broken or merged into the background)
    blue    wrong shape   (not card-proportioned; often a shadow or a book)
    grey    too large / too thin
"""

from typing import Optional

import cv2
import numpy as np

from .detect import Diagnostics

VERDICT_COLOURS = {
    "accepted": (90, 230, 110),
    "too small": (70, 70, 235),
    "not a quad": (60, 170, 250),
    "wrong shape": (240, 170, 70),
    "too large": (150, 150, 150),
    "too thin": (150, 150, 150),
    "skewed": (180, 120, 200),
    "clipped": (150, 150, 150),
}

# Plain-English advice per failure mode, shown right where the user needs it.
ADVICE = {
    "too small": "move the card closer",
    "not a quad": "edge is broken or merged - darker background",
    "wrong shape": "not card-shaped - probably not the card",
    "too large": "card fills nearly the whole frame",
    "too thin": "viewed too steeply - flatten the card",
    "skewed": "not rectangular in view - background sliver, not a card",
    "clipped": "partly out of frame - move the card fully into view",
}


def render(diag: Diagnostics, frame_shape, height: int = 540) -> np.ndarray:
    """Build the debug panel: edge map, candidate outlines, and verdicts."""
    edges = diag.edges
    if edges.size <= 1:
        return np.zeros((height, 720, 3), np.uint8)

    # Edge map dimmed to grey so coloured outlines stay readable on top.
    canvas = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    canvas = (canvas * 0.45).astype(np.uint8)

    accepted = 0
    for cand in diag.candidates:
        colour = VERDICT_COLOURS.get(cand.verdict, (200, 200, 200))
        cv2.drawContours(canvas, [cand.contour], -1, colour, 1, cv2.LINE_AA)
        if cand.quad is not None:
            cv2.polylines(canvas, [cand.quad.astype(np.int32)], True, colour,
                          2 if cand.verdict == "accepted" else 1, cv2.LINE_AA)
        if cand.verdict == "accepted":
            accepted += 1
            for corner in cand.quad.astype(np.int32):
                cv2.circle(canvas, tuple(corner), 4, colour, -1, cv2.LINE_AA)

    # --- header ---------------------------------------------------------
    header = np.full((78, canvas.shape[1], 3), 22, np.uint8)
    edge_density = float((edges > 0).mean())
    cv2.putText(header, f"edges found: {diag.contour_count} shapes   "
                        f"edge density {edge_density:.1%}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)

    if accepted:
        cv2.putText(header, "CARD FOUND", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 110), 2, cv2.LINE_AA)
    elif not diag.candidates:
        # No contour even reached the checks -- almost always contrast.
        cv2.putText(header, "no shapes at all - background too similar to the card",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 235), 1, cv2.LINE_AA)
    else:
        worst = diag.candidates[0]
        cv2.putText(header, f"rejected: {worst.verdict} - {ADVICE.get(worst.verdict, '')}",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    VERDICT_COLOURS.get(worst.verdict, (200, 200, 200)), 1, cv2.LINE_AA)

    cv2.putText(header, "green=accepted  red=too small  orange=not a quad  "
                        "blue=wrong shape",
                (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)

    panel = np.vstack([header, canvas])

    # --- per-candidate list ---------------------------------------------
    rows = min(len(diag.candidates), 6)
    if rows:
        listing = np.full((18 * rows + 10, panel.shape[1], 3), 16, np.uint8)
        for i, cand in enumerate(diag.candidates[:rows]):
            colour = VERDICT_COLOURS.get(cand.verdict, (200, 200, 200))
            cv2.putText(listing, f"{cand.verdict:<12} {cand.detail}",
                        (8, 16 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        colour, 1, cv2.LINE_AA)
        panel = np.vstack([panel, listing])

    scale = height / panel.shape[0]
    if scale < 1.0:
        panel = cv2.resize(panel, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    return panel
