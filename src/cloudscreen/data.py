"""Dataset helpers for the CloudSEN12+ subset prepared by scripts/prepare_data.py.

Each split is stored as two .npy files that are memory-mapped, so the whole
dataset never has to fit in RAM:

    data/<split>_images.npy  uint16  (N, 4, 512, 512)   Sentinel-2 L1C digital numbers
    data/<split>_labels.npy  uint8   (N, 512, 512)      0 clear, 1 thick, 2 thin, 3 shadow
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Bands kept from Sentinel-2 L1C: blue, green, red, near-infrared.
# A small satellite imager is most likely to carry these four.
BANDS = ["B02", "B03", "B04", "B08"]
CLASSES = ["clear", "thick cloud", "thin cloud", "cloud shadow"]
NUM_CLASSES = len(CLASSES)

# L1C values are top-of-atmosphere reflectance x 10000.
REFLECTANCE_SCALE = 10000.0


IGNORE_INDEX = 255   # padding and no-data pixels


def load_split(data_dir, split):
    """Memory-mapped images and labels, plus the indexes of tiles that were
    downloaded successfully."""
    data_dir = Path(data_dir)
    images = np.load(data_dir / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(data_dir / f"{split}_labels.npy", mmap_mode="r")
    assert len(images) == len(labels), "image and label counts differ"
    done_file = data_dir / f"{split}_done.npy"
    ok = np.flatnonzero(np.load(done_file)) if done_file.exists() else np.arange(len(images))
    return images, labels, ok


def normalise(x):
    """uint16 digital numbers -> float32 reflectance, clipped to [0, 1]."""
    x = x.astype(np.float32) / REFLECTANCE_SCALE
    return np.clip(x, 0.0, 1.0)


class CloudTiles(Dataset):
    """Returns (image, label) pairs.

    train=True  -> random crop of `crop` pixels plus random flips/rotations
    train=False -> the full 512 x 512 tile, no augmentation
    """

    def __init__(self, data_dir, split, crop=256, train=False):
        self.data_dir, self.split = data_dir, split
        _, _, self.ok = load_split(data_dir, split)
        self.images = self.labels = None   # opened lazily in each worker:
        self.crop = crop                   # memory maps can't be passed to
        self.train = train                 # worker processes on Windows

    def __len__(self):
        return len(self.ok)

    def __getitem__(self, k):
        if self.images is None:
            self.images, self.labels, _ = load_split(self.data_dir, self.split)
        i = self.ok[k]
        x = normalise(np.asarray(self.images[i]))
        y = np.asarray(self.labels[i]).astype(np.int64)

        if self.train:
            h, w = y.shape
            top = np.random.randint(0, h - self.crop + 1)
            left = np.random.randint(0, w - self.crop + 1)
            x = x[:, top:top + self.crop, left:left + self.crop]
            y = y[top:top + self.crop, left:left + self.crop]
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1, :], y[::-1, :]
            k = np.random.randint(4)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)

        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
