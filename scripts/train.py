"""Train the FP32 cloud-screening model.

    python scripts/train.py --epochs 20

Trains on random 256 x 256 crops (fits a 4 GB laptop GPU with mixed
precision), validates on full 512 x 512 tiles after each epoch and keeps the
checkpoint with the best validation mIoU.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cloudscreen.data import IGNORE_INDEX, CloudTiles, NUM_CLASSES
from cloudscreen.metrics import ConfusionMatrix
from cloudscreen.model import build_model, count_parameters


def dice_loss(logits, target, eps=1.0):
    valid = (target != IGNORE_INDEX).unsqueeze(1).float()
    probs = logits.softmax(1) * valid
    onehot = F.one_hot(target.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2).float() * valid
    inter = (probs * onehot).sum((0, 2, 3))
    union = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = ConfusionMatrix()
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            pred = model(x.to(device)).argmax(1)
        cm.update(pred.cpu().numpy(), y.numpy())
    return cm.summary()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")

    train_ds = CloudTiles(args.data, "train", crop=args.crop, train=True)
    val_ds = CloudTiles(args.data, "val", train=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=4, num_workers=args.workers)
    print(f"train tiles {len(train_ds)}, val tiles {len(val_ds)}")

    model = build_model().to(device)
    print(f"parameters: {count_parameters(model) / 1e6:.2f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history, best, step = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y, ignore_index=IGNORE_INDEX) + dice_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        val = evaluate(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0, 1), **val}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val["miou"] > best:
            best = val["miou"]
            torch.save(model.state_dict(), out / "best_fp32.pth")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        if args.max_steps and step >= args.max_steps:
            break

    print(f"best val mIoU {best:.4f}")


if __name__ == "__main__":
    main()
