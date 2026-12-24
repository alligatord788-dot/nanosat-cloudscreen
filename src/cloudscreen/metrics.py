"""Segmentation metrics computed from a running confusion matrix."""
import numpy as np

from .data import CLASSES, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, num_classes=NUM_CLASSES):
        self.n = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, target):
        """pred, target: integer arrays of the same shape."""
        pred = np.asarray(pred).ravel()
        target = np.asarray(target).ravel()
        keep = target < self.n          # ignore any no-data value
        idx = target[keep] * self.n + pred[keep]
        self.mat += np.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def summary(self):
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        iou = tp / np.maximum(m.sum(0) + m.sum(1) - tp, 1)
        out = {f"iou_{c.replace(' ', '_')}": float(v) for c, v in zip(CLASSES, iou)}
        out["miou"] = float(iou.mean())
        out["pixel_accuracy"] = float(tp.sum() / max(m.sum(), 1))

        # Binary "cloud" view used for the onboard decision: thick + thin cloud
        # (classes 1 and 2) against everything else.
        cloud = [1, 2]
        actual_cloud = m[cloud, :].sum()
        found_cloud = m[np.ix_(cloud, cloud)].sum()
        predicted_cloud = m[:, cloud].sum()
        out["cloud_recall"] = float(found_cloud / max(actual_cloud, 1))
        out["cloud_precision"] = float(found_cloud / max(predicted_cloud, 1))
        return out
