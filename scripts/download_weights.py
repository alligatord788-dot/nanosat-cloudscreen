"""Download ImageNet weights for the MobileNetV2 encoder once and save the
initialised network, so training can run offline.

    python scripts/download_weights.py
"""
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

from cloudscreen.data import BANDS, NUM_CLASSES
from cloudscreen.model import PRETRAINED_INIT


def main():
    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",   # first conv is adapted to 4 bands by smp
        in_channels=len(BANDS),
        classes=NUM_CLASSES,
    )
    PRETRAINED_INIT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), PRETRAINED_INIT)
    print(f"saved {PRETRAINED_INIT}")


if __name__ == "__main__":
    main()
