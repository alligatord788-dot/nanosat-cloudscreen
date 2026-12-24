"""Figures for the README and the onboard downlink decision demo.

    python scripts/make_figures.py

Reads the test predictions written by benchmark.py and makes:
  results/examples.png        RGB tile, human label, FP32 and INT8 masks
  results/training_curve.png  validation mIoU per epoch
  results/downlink_decision.json  what a simple onboard rule would downlink
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from cloudscreen.data import CLASSES, load_split, normalise

COLOURS = ["#2E7D32", "#FFFFFF", "#90CAF9", "#424242"]   # clear, thick, thin, shadow
CMAP = ListedColormap(COLOURS)
BYTES_PER_TILE = 4 * 512 * 512 * 2      # 4 bands, uint16
CLOUD_LIMIT = 0.6                        # drop a tile if >= 60 % of it is cloud


def rgb(tile):
    x = normalise(np.asarray(tile))[[2, 1, 0]].transpose(1, 2, 0)   # B04, B03, B02
    return np.clip(x * 3.5, 0, 1)                                    # simple brightening


def cloud_fraction(mask):
    return float(np.isin(mask, [1, 2]).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results")
    p.add_argument("--checkpoints", default="checkpoints")
    args = p.parse_args()
    res = Path(args.results)

    images, labels, ok = load_split(args.data, "test")
    images, labels = images[ok], np.asarray(labels[ok])      # same tile order as benchmark.py
    fp32 = np.load(res / "test_preds_fp32.npy")
    int8 = np.load(res / "test_preds_int8.npy")

    # Example tiles: pick a clear, a cloudy, a mixed and a shadow-heavy tile.
    frac = np.array([cloud_fraction(m) for m in labels])
    shadow = np.array([(m == 3).mean() for m in labels])
    picks = [int(np.argmin(np.abs(frac - 0.02))), int(np.argmin(np.abs(frac - 0.95))),
             int(np.argmin(np.abs(frac - 0.5))), int(np.argmax(shadow))]

    fig, axes = plt.subplots(len(picks), 4, figsize=(12, 3 * len(picks)))
    for r, i in enumerate(picks):
        panels = [rgb(images[i]), labels[i], fp32[i], int8[i]]
        titles = ["Sentinel-2 RGB", "Human label", "FP32 model", "INT8 model"]
        for c, (img, t) in enumerate(zip(panels, titles)):
            ax = axes[r, c]
            if c == 0:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=CMAP, vmin=0, vmax=3, interpolation="nearest")
            if r == 0:
                ax.set_title(t)
            ax.axis("off")
        decision = "discard" if cloud_fraction(int8[i]) >= CLOUD_LIMIT else "downlink"
        axes[r, 3].text(1.02, 0.5, f"cloud {100 * cloud_fraction(int8[i]):.0f}%\n-> {decision}",
                        transform=axes[r, 3].transAxes, va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="k") for c in COLOURS]
    fig.legend(handles, CLASSES, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 0.92, 1))
    fig.savefig(res / "examples.png", dpi=110)
    plt.close(fig)

    hist_path = Path(args.checkpoints) / "history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot([h["epoch"] for h in hist], [100 * h["miou"] for h in hist], marker="o")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation mIoU (%)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(res / "training_curve.png", dpi=110)
        plt.close(fig)

    # Onboard rule: downlink a tile only if the INT8 model sees < 60 % cloud.
    pred_frac = np.array([cloud_fraction(m) for m in int8])
    keep = pred_frac < CLOUD_LIMIT
    truly_cloudy = frac >= CLOUD_LIMIT
    summary = {
        "rule": f"discard tile if predicted cloud fraction >= {CLOUD_LIMIT}",
        "test_tiles": int(len(keep)),
        "tiles_downlinked": int(keep.sum()),
        "tiles_discarded": int((~keep).sum()),
        "raw_MB_without_screening": len(keep) * BYTES_PER_TILE / 1e6,
        "raw_MB_with_screening": int(keep.sum()) * BYTES_PER_TILE / 1e6,
        "discarded_tiles_that_were_truly_cloudy": int((~keep & truly_cloudy).sum()),
        "usable_tiles_wrongly_discarded": int((~keep & ~truly_cloudy).sum()),
    }
    (res / "downlink_decision.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
