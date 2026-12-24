"""Compare the FP32 and INT8 models on the held-out test split.

    python scripts/benchmark.py

For each model this reports accuracy (per-class IoU, mIoU, cloud recall and
precision), file size and time per 512 x 512 tile. Both models run through
ONNX Runtime on the CPU, so the comparison is like for like. The FP32 PyTorch
model on the laptop GPU is timed as an extra reference.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from cloudscreen.data import CLASSES, load_split, normalise
from cloudscreen.metrics import ConfusionMatrix
from cloudscreen.model import build_model


def time_per_tile(fn, x, warmup=5, runs=50):
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000.0


def run_onnx(path, images, labels):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    cm = ConfusionMatrix()
    preds = np.zeros(labels.shape, dtype=np.uint8)
    for i in range(len(images)):
        x = normalise(np.asarray(images[i]))[None]
        pred = sess.run(None, {name: x})[0].argmax(1)[0]
        preds[i] = pred
        cm.update(pred, labels[i])
    x = normalise(np.asarray(images[0]))[None]
    ms = time_per_tile(lambda a: sess.run(None, {name: a}), x)
    return cm.summary(), ms, preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--models", default="models")
    p.add_argument("--checkpoint", default="checkpoints/best_fp32.pth")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images, labels, ok = load_split(args.data, "test")
    images, labels = images[ok], np.asarray(labels[ok])      # ~500 tiles, fits in RAM
    print(f"test tiles: {len(images)}")

    rows = {}
    for tag in ("fp32", "int8"):
        path = Path(args.models) / f"cloudscreen_{tag}.onnx"
        metrics, ms, preds = run_onnx(path, images, labels)
        rows[tag] = {"size_mb": path.stat().st_size / 1e6, "cpu_ms_per_tile": ms, **metrics}
        np.save(out / f"test_preds_{tag}.npy", preds)
        print(tag, json.dumps(rows[tag]))

    gpu_ms = None
    if torch.cuda.is_available():
        model = build_model(pretrained_init=None)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        model = model.cuda().eval()
        x = torch.from_numpy(normalise(np.asarray(images[0]))[None]).cuda()

        @torch.no_grad()
        def fwd(a):
            model(a)
            torch.cuda.synchronize()
        gpu_ms = time_per_tile(fwd, x)

    info = {
        "test_tiles": int(len(images)),
        "cpu": platform.processor(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
        "gpu_fp32_ms_per_tile": gpu_ms,
    }
    (out / "results.json").write_text(json.dumps({"models": rows, "info": info}, indent=2))

    f, q = rows["fp32"], rows["int8"]
    lines = [
        "| Metric | FP32 | INT8 | Change |",
        "|---|---:|---:|---:|",
        f"| Model size (MB) | {f['size_mb']:.2f} | {q['size_mb']:.2f} | {f['size_mb'] / q['size_mb']:.1f}x smaller |",
        f"| CPU time per 512x512 tile (ms) | {f['cpu_ms_per_tile']:.1f} | {q['cpu_ms_per_tile']:.1f} | {f['cpu_ms_per_tile'] / q['cpu_ms_per_tile']:.2f}x faster |",
        f"| mIoU (%) | {100 * f['miou']:.1f} | {100 * q['miou']:.1f} | {100 * (q['miou'] - f['miou']):+.1f} pts |",
        f"| Cloud recall (%) | {100 * f['cloud_recall']:.1f} | {100 * q['cloud_recall']:.1f} | {100 * (q['cloud_recall'] - f['cloud_recall']):+.1f} pts |",
        f"| Cloud precision (%) | {100 * f['cloud_precision']:.1f} | {100 * q['cloud_precision']:.1f} | {100 * (q['cloud_precision'] - f['cloud_precision']):+.1f} pts |",
        f"| Pixel accuracy (%) | {100 * f['pixel_accuracy']:.1f} | {100 * q['pixel_accuracy']:.1f} | {100 * (q['pixel_accuracy'] - f['pixel_accuracy']):+.1f} pts |",
    ]
    for c in CLASSES:
        k = f"iou_{c.replace(' ', '_')}"
        lines.append(f"| IoU {c} (%) | {100 * f[k]:.1f} | {100 * q[k]:.1f} | {100 * (q[k] - f[k]):+.1f} pts |")
    (out / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if gpu_ms:
        print(f"FP32 on {info['gpu']} (PyTorch): {gpu_ms:.1f} ms per tile")


if __name__ == "__main__":
    main()
