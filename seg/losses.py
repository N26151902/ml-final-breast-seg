import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE


class DiceLoss(nn.Module):
    """Multi-class soft Dice over valid pixels (label != 255)."""

    def __init__(self, num_classes, smooth=1.0):
        super().__init__()
        self.n, self.smooth = num_classes, smooth

    def forward(self, logits, target):
        valid = (target != IGNORE).unsqueeze(1).float()
        t = target.clone()
        t[t == IGNORE] = 0
        prob = logits.float().softmax(1) * valid
        onehot = F.one_hot(t, self.n).permute(0, 3, 1, 2).float() * valid
        dims = (0, 2, 3)
        inter = (prob * onehot).sum(dims)
        denom = prob.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        present = onehot.sum(dims) > 0  # only average over classes present in this batch
        return 1 - dice[present].mean() if present.any() else logits.sum() * 0


class SegLoss(nn.Module):
    """ce | wce | ce_dice | wce_dice"""

    def __init__(self, kind, num_classes, class_weights=None):
        super().__init__()
        w = class_weights if kind.startswith("wce") else None
        self.ce = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
        self.dice = DiceLoss(num_classes) if kind.endswith("dice") else None

    def forward(self, logits, target):
        loss = self.ce(logits.float(), target)
        if self.dice is not None:
            loss = loss + self.dice(logits, target)
        return loss
