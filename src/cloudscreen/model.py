"""The cloud-screening network: a U-Net with a MobileNetV2 encoder.

MobileNetV2 was designed for phones, so it is small (a few million weights)
and made of operations that quantise well to INT8, which is what an onboard
accelerator wants.
"""
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

from .data import BANDS, NUM_CLASSES

PRETRAINED_INIT = Path("weights/unet_mobilenetv2_init.pth")


def build_model(pretrained_init=PRETRAINED_INIT):
    """Build the network. If the ImageNet-initialised weights saved by
    scripts/download_weights.py exist, start from them; otherwise start from
    random weights."""
    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=len(BANDS),
        classes=NUM_CLASSES,
    )
    if pretrained_init is not None and Path(pretrained_init).exists():
        state = torch.load(pretrained_init, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"initialised from {pretrained_init}")
    elif pretrained_init is not None:
        print("no pretrained init found, starting from random weights")
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
