"""Perceptual-hash retrieval baseline.

This is deliberately the *simplest* thing that identifies a card end-to-end, and
it exists for two reasons:

1. It makes the whole pipeline (camera -> detect -> rectify -> identify -> price)
   runnable today, before any GPU training happens.
2. It is the accuracy floor the TAO-trained embedding model has to beat. Without
   a baseline, "the model works" is unfalsifiable.

Two hashes are computed per card: one over the whole card and one over the
artwork window. The full-card hash captures layout and border; the artwork hash
is what actually separates two cards that share a template.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .. import config

HASH_SIDE = 8       # 8x8 retained DCT coefficients -> 64 bits
DCT_SIDE = 32       # image is reduced to 32x32 before the DCT

# Artwork window as a fraction of card width/height. Standard-layout cards put
# the illustration here; full-art cards bleed past it, which costs some accuracy
# but never breaks the match because the full-card hash still votes.
ART_BOX = (0.06, 0.11, 0.94, 0.54)  # x0, y0, x1, y1

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(gray: np.ndarray) -> np.uint64:
    """64-bit DCT perceptual hash of a single-channel image."""
    small = cv2.resize(gray, (DCT_SIDE, DCT_SIDE), interpolation=cv2.INTER_AREA)
    coeffs = cv2.dct(small.astype(np.float32))
    block = coeffs[:HASH_SIDE, :HASH_SIDE].flatten()

    # Drop the DC term before taking the median: it encodes mean brightness,
    # which varies with camera exposure and would bias every other bit.
    median = np.median(block[1:])
    bits = block > median

    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return np.uint64(value)


def _artwork(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = ART_BOX
    crop = gray[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return crop if crop.size else gray


def signature(image: np.ndarray) -> np.ndarray:
    """Two-hash signature (full card, artwork) for a card image, as uint64[2]."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Equalizing before hashing narrows the gap between flat-lit scan art and a
    # camera frame shot under a desk lamp.
    gray = cv2.equalizeHist(gray)
    return np.array([phash(gray), phash(_artwork(gray))], dtype=np.uint64)


def hamming(query: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Row-wise Hamming distance between a uint64[k] query and a uint64[n, k] table."""
    xor = np.bitwise_xor(table, query.reshape(1, -1))
    as_bytes = xor.view(np.uint8).reshape(table.shape[0], -1)
    return _POPCOUNT[as_bytes].sum(axis=1).astype(np.int32)


@dataclass
class Match:
    card: Dict
    distance: int
    confidence: float


class PHashIndex:
    """Brute-force index over the catalog.

    ~20k rows x 2 hashes is a few hundred KB, so an exhaustive scan costs well
    under a millisecond -- an ANN structure would be pure overhead at this size.
    """

    def __init__(self, hashes: np.ndarray, cards: List[Dict]):
        if len(hashes) != len(cards):
            raise ValueError(f"hash/card count mismatch: {len(hashes)} vs {len(cards)}")
        self.hashes = np.ascontiguousarray(hashes, dtype=np.uint64)
        self.cards = cards
        self.n_bits = self.hashes.shape[1] * 64

    def __len__(self) -> int:
        return len(self.cards)

    def query(self, image: np.ndarray, top_k: int = 5) -> List[Match]:
        """Identify a rectified card crop.

        The crop's 180-degree rotation is ambiguous after rectification (a card
        upside down in frame yields a valid quad either way), so both
        orientations are searched and the better one wins.
        """
        candidates = [signature(image), signature(cv2.rotate(image, cv2.ROTATE_180))]

        best: Optional[np.ndarray] = None
        for sig in candidates:
            dist = hamming(sig, self.hashes)
            if best is None or dist.min() < best.min():
                best = dist

        order = np.argpartition(best, min(top_k, len(best) - 1))[:top_k]
        order = order[np.argsort(best[order])]

        results: List[Match] = []
        for idx in order:
            distance = int(best[idx])
            results.append(
                Match(
                    card=self.cards[idx],
                    distance=distance,
                    confidence=1.0 - distance / float(self.n_bits),
                )
            )
        return results

    def save(self, path=None) -> None:
        path = path or config.PHASH_INDEX
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            hashes=self.hashes,
            card_ids=np.array([c["id"] for c in self.cards], dtype=object),
        )

    @classmethod
    def load(cls, cards: Sequence[Dict], path=None) -> "PHashIndex":
        path = path or config.PHASH_INDEX
        if not path.exists():
            raise FileNotFoundError(
                f"No index at {path}. Run: python scripts/build_index.py"
            )
        blob = np.load(path, allow_pickle=True)
        by_id = {c["id"]: c for c in cards}

        # A card can be in the index but absent from the catalog if the catalog
        # was rebuilt after the index. Drop those rows from *both* arrays so the
        # hash/card alignment the constructor relies on is preserved.
        keep, ordered = [], []
        for row, card_id in enumerate(blob["card_ids"]):
            card = by_id.get(card_id)
            if card is not None:
                keep.append(row)
                ordered.append(card)

        return cls(blob["hashes"][keep], ordered)
