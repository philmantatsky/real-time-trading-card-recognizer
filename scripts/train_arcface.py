"""Retrain the card embedder with ArcFace instead of triplet loss.

WHY: TAO's ml_recog hardcodes TripletMarginLoss, and triplet is the specific
thing that fails here. Measured on this exact task (Pokemon cards, ResNet-50,
~20k classes, synthetic training, real-photo evaluation) in arXiv 2607.02090:

    triplet loss   1.7% top-1 on real photos   <- collapses
    ArcFace       85.1% top-1 on real photos   <- transfers

Our triplet model reproduced that failure exactly: 98.55% on synthetic data,
essentially zero on real photographs. ArcFaceLoss already ships inside the
container's pytorch_metric_learning; TAO simply does not expose it. So this
trains TAO's own model graph -- keeping the ONNX export, TensorRT engine and
gallery pipeline unchanged -- and swaps only the objective.

Two practical consequences of the swap:
  * ArcFace is classification-style, so it needs NO per-class batch sampler.
    Plain shuffled batches work, unlike triplet which needs k images per class.
  * The margin head has its own learnable weights, which MUST be handed to the
    optimizer or the loss silently never trains.

Runs inside the TAO container.
"""

import argparse
import json
import os
import time

import torch
from omegaconf import OmegaConf
from pytorch_metric_learning import losses
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from nvidia_tao_pytorch.cv.metric_learning_recognition.model.build_nn_model import build_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_cfg(pretrained, feat_dim):
    """Minimal config for TAO's build_model, matching specs/ml_recog_train.yaml."""
    return OmegaConf.create({
        "model": {
            "backbone": "resnet_50",
            "pretrain_choice": "",
            "pretrained_model_path": pretrained,
            "pretrained_trunk_path": None,
            "pretrained_embedder_path": None,
            "input_width": 224,
            "input_height": 224,
            "input_channels": 3,
            "feat_dim": feat_dim,
        },
        # build_model also reads train.train_trunk / train.train_embedder to
        # decide which parts require grad. Both stay trainable here.
        "train": {
            "train_trunk": True,
            "train_embedder": True,
        },
    })


def build_loaders(data_dir, batch_size, workers):
    # The dataset on disk is already camera-augmented, so this stays light --
    # just enough jitter to stop the model memorising individual files.
    # NOTE: no horizontal flip. A mirrored card does not exist, and flip
    # invariance would discard the text/symbol cues separating similar cards.
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        transforms.RandomAdjustSharpness(2.0, p=0.3),
        transforms.ColorJitter(0.2, 0.2, 0.1, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_tf)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=workers, pin_memory=True, drop_last=True,
                          persistent_workers=workers > 0)
    return train_ds, train_dl


def eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def evaluate(model, ref_dir, query_dir, batch_size, workers, device):
    """Retrieval accuracy: embed the clean gallery, match degraded queries."""
    model.eval()
    tf = eval_transform()

    def embed_all(path):
        ds = datasets.ImageFolder(path, tf)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=True)
        vecs, labels = [], []
        for x, y in dl:
            v = model(x.to(device, non_blocking=True))
            vecs.append(torch.nn.functional.normalize(v.float(), dim=1).cpu())
            labels.append(y)
        return torch.cat(vecs), torch.cat(labels), ds.classes

    g, gl, gc = embed_all(ref_dir)
    q, ql, qc = embed_all(query_dir)

    # Folder indices differ between splits; compare by class NAME.
    gnames = [gc[i] for i in gl.tolist()]
    qnames = [qc[i] for i in ql.tolist()]

    g = g.to(device)
    hits = 0
    for start in range(0, len(q), 256):
        chunk = q[start:start + 256].to(device)
        best = (chunk @ g.T).argmax(dim=1).cpu().tolist()
        for j, bi in enumerate(best):
            if gnames[bi] == qnames[start + j]:
                hits += 1
    model.train()
    return hits / max(len(q), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="/data")
    ap.add_argument("--pretrained", default="/models/retail_object_recognition.pth")
    ap.add_argument("--out", default="/results/arcface")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--feat-dim", type=int, default=2048)
    ap.add_argument("--trunk-lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--margin", type=float, default=28.6)
    ap.add_argument("--scale", type=float, default=64.0)
    # Evaluating 8k images costs about as much as an epoch of training, and
    # this machine sleeps after 5h idle -- so do not pay it every epoch.
    ap.add_argument("--eval-every", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch " + torch.__version__ + "  device=" + device, flush=True)

    train_ds, train_dl = build_loaders(args.data, args.batch, args.workers)
    n_classes = len(train_ds.classes)
    print("train: {:,} images / {:,} classes".format(len(train_ds), n_classes), flush=True)

    model = build_model(make_cfg(args.pretrained, args.feat_dim)).to(device)

    # ArcFace keeps a learnable (n_classes x feat_dim) weight matrix. Forgetting
    # to optimise it is the classic silent failure: the loss looks sane and the
    # model never learns anything.
    loss_fn = losses.ArcFaceLoss(num_classes=n_classes,
                                 embedding_size=args.feat_dim,
                                 margin=args.margin, scale=args.scale).to(device)

    trunk_params, head_params = [], []
    for name, param in model.named_parameters():
        (trunk_params if name.startswith("trunk") else head_params).append(param)
    print("trunk tensors {} / head tensors {}".format(len(trunk_params), len(head_params)),
          flush=True)

    opt = torch.optim.AdamW([
        {"params": trunk_params, "lr": args.trunk_lr},
        {"params": head_params, "lr": args.head_lr},
        {"params": list(loss_fn.parameters()), "lr": args.head_lr},
    ], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    ref_dir = os.path.join(args.data, "reference")
    query_dir = os.path.join(args.data, "query")
    history, best = [], 0.0

    for epoch in range(args.epochs):
        model.train()
        total, seen, t0 = 0.0, 0, time.time()
        for i, (x, y) in enumerate(train_dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                emb = model(x)
                loss = loss_fn(emb.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * x.size(0)
            seen += x.size(0)
            if i % 100 == 0:
                print("  ep{} step {}/{} loss {:.4f}".format(
                    epoch, i, len(train_dl), total / max(seen, 1)), flush=True)
        sched.step()

        last_epoch = (epoch == args.epochs - 1)
        if last_epoch or (epoch + 1) % args.eval_every == 0:
            acc = evaluate(model, ref_dir, query_dir, args.batch, args.workers, device)
            history.append({"epoch": epoch, "loss": total / max(seen, 1), "top1": acc})
            print("epoch {}: loss {:.4f}  retrieval top-1 {:.4f}  ({:.0f}s)".format(
                epoch, total / max(seen, 1), acc, time.time() - t0), flush=True)
            if acc >= best:
                best = acc
                torch.save({"model": model.state_dict(), "epoch": epoch, "top1": acc},
                           os.path.join(args.out, "arcface_best.pth"))
        else:
            print("epoch {}: loss {:.4f}  ({:.0f}s)".format(
                epoch, total / max(seen, 1), time.time() - t0), flush=True)
            # Always keep a latest checkpoint so a crash never loses the run.
            torch.save({"model": model.state_dict(), "epoch": epoch, "top1": best},
                       os.path.join(args.out, "arcface_last.pth"))

    with open(os.path.join(args.out, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)

    # Export the BACKBONE only. The ArcFace margin head is a training-time
    # device; inference needs just the embedding, so this ONNX is a drop-in
    # replacement for the triplet model in the existing TensorRT pipeline.
    ckpt = torch.load(os.path.join(args.out, "arcface_best.pth"), map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    onnx_path = os.path.join(args.out, "card_embedder_arcface.onnx")
    torch.onnx.export(
        model, torch.randn(1, 3, 224, 224, device=device), onnx_path,
        input_names=["input"], output_names=["fc_pred"], opset_version=17,
    )
    print("\nbest retrieval top-1: {:.4f}".format(best))
    print("onnx -> " + onnx_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
