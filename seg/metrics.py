"""Confusion-matrix based metrics. Pixels labelled 255 are excluded.

The confusion matrix is accumulated over every valid pixel of the whole split
(dataset-level), then per-class IoU / Dice / precision / recall are derived from it.
A class that never appears in either the label or the prediction gets NaN and is
skipped in the mean.
"""
import numpy as np
import torch

from .data import CLASS_NAMES, IGNORE, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, n=NUM_CLASSES):
        self.n = n
        self.mat = np.zeros((n, n), dtype=np.int64)  # rows = ground truth, cols = prediction

    def update(self, pred, target):
        if isinstance(pred, torch.Tensor):
            pred, target = pred.detach().cpu().numpy(), target.detach().cpu().numpy()
        m = target != IGNORE
        idx = target[m].astype(np.int64) * self.n + pred[m].astype(np.int64)
        self.mat += np.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        fp, fn = m.sum(0) - tp, m.sum(1) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (tp + fp + fn)
            dice = 2 * tp / (2 * tp + fp + fn)
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
        res = {
            "mIoU": float(np.nanmean(iou)),
            "mDice": float(np.nanmean(dice)),
            "pixel_acc": float(tp.sum() / max(m.sum(), 1)),
        }
        for i, name in enumerate(CLASS_NAMES[: self.n]):
            res[f"IoU_{name}"] = float(iou[i])
            res[f"Dice_{name}"] = float(dice[i])
            res[f"Prec_{name}"] = float(precision[i])
            res[f"Rec_{name}"] = float(recall[i])
        return res
