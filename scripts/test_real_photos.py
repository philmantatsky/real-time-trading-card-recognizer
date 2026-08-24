"""The benchmark that actually matters: real photographs, not synthetic ones.

Loads a trained checkpoint directly in PyTorch (no TensorRT, no prebuilt
gallery) and asks one question -- given a real photo of a card, does the correct
card come back?

Ground truth was established with ORB keypoint matching, which identified both
cards confidently (Mareep 150 inliers, Charizard V 20 inliers).

The triplet model scored zero here while scoring 98.55% on synthetic data, which
is why every future claim gets checked against this file first.

Runs inside the TAO container.
"""

import argparse
import glob
import json
import os
import random

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from torchvision import transforms

from nvidia_tao_pytorch.cv.metric_learning_recognition.model.build_nn_model import build_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CARD_W, CARD_H = 440, 614

# (crop file, true card id, label) -- truth from ORB keypoint matching.
CASES = [
    ("dx_440065.png", "swsh7-54", "Mareep (non-holo)"),
    ("dx_433572.png", "swshp-SWSH260", "Charizard V (full-art holo)"),
]


def make_cfg(feat_dim):
    return OmegaConf.create({
        "model": {
            "backbone": "resnet_50", "pretrain_choice": "",
            "pretrained_model_path": None, "pretrained_trunk_path": None,
            "pretrained_embedder_path": None,
            "input_width": 224, "input_height": 224, "input_channels": 3,
            "feat_dim": feat_dim,
        },
        "train": {"train_trunk": True, "train_embedder": True},
    })


def load_catalog(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="/results/arcface/arcface_best.pth")
    ap.add_argument("--catalog", default="/catalog/cards.jsonl")
    ap.add_argument("--images", default="/cards/small")
    ap.add_argument("--captures", default="/captures")
    ap.add_argument("--feat-dim", type=int, default=2048)
    ap.add_argument("--distractors", type=int, default=3000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(make_cfg(args.feat_dim)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print("checkpoint: {}  (epoch {}, synthetic top-1 {:.4f})".format(
        os.path.basename(args.checkpoint), ckpt.get("epoch", "?"), ckpt.get("top1", 0)))

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    @torch.no_grad()
    def embed(bgr):
        img = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = tf(rgb).unsqueeze(0).to(device)
        v = model(x).float()
        return torch.nn.functional.normalize(v, dim=1)[0]

    cards = load_catalog(args.catalog)
    by_id = {c["id"]: c for c in cards}

    def art_path(card):
        return os.path.join(args.images, card.get("set_id") or "unknown",
                            card["id"] + ".png")

    # Candidate pool: every printing of the target names, plus distractors.
    names = {by_id[cid]["name"] for _, cid, _ in CASES if cid in by_id}
    pool = [c for c in cards if c["name"] in names and os.path.exists(art_path(c))]
    others = [c for c in cards if c["name"] not in names and os.path.exists(art_path(c))]
    random.seed(0)
    pool += random.sample(others, min(args.distractors, len(others)))
    print("candidate pool: {:,} cards\n".format(len(pool)))

    vecs, ids = [], []
    for c in pool:
        art = cv2.imdecode(np.fromfile(art_path(c), dtype=np.uint8), cv2.IMREAD_COLOR)
        if art is None:
            continue
        art = cv2.resize(art, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)
        vecs.append(embed(art))
        ids.append(c["id"])
    gallery = torch.stack(vecs)

    passed = 0
    for fname, truth_id, label in CASES:
        path = os.path.join(args.captures, fname)
        if not os.path.exists(path):
            print("{}: capture missing ({})".format(label, fname))
            continue
        crop = cv2.imread(path)
        sims = (gallery @ embed(crop)).cpu().numpy()
        order = np.argsort(-sims)

        rank = next((i + 1 for i, j in enumerate(order) if ids[j] == truth_id), None)
        print("=== {} ===".format(label))
        print("  truth: {}   rank: {}".format(truth_id, rank if rank else ">pool"))
        for i, j in enumerate(order[:5], 1):
            mark = "  <<< CORRECT" if ids[j] == truth_id else ""
            nm = by_id[ids[j]]["name"][:24]
            print("   {}. {:.4f}  {:<16} {}{}".format(i, sims[j], ids[j], nm, mark))
        if rank == 1:
            passed += 1
        print()

    print("{}/{} real photos identified correctly".format(passed, len(CASES)))
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
