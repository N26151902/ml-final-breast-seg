"""Training on large random crops of the full Train ROIs, and sliding-window validation.

The patch dataset gives the model a fixed 512x512 view (~0.25 mm). An in-situ duct is
often 0.3-1 mm wide, so the model rarely sees the whole duct outline that tells in-situ
from invasive tumour. RoiCropDataset instead cuts a random crop (e.g. 1024x1024) at a
random position of a Train ROI, so the model sees a larger area and patch borders are
no longer fixed.

Only Train-split ROIs are read for training. Validation still scores the official
Validation patches: the ROI is predicted with overlapping windows (as in predict_sw.py),
cut back into the patches, and compared with the patch labels.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from .data import IGNORE, MEAN, STD
from .metrics import ConfusionMatrix

SPLIT_FOLDER = {"train": "train", "val": "validation", "test": "test"}
Image.MAX_IMAGE_PIXELS = None


def _gray(path):
    a = np.array(Image.open(path))
    return a[..., 0] if a.ndim == 3 else a


def load_roi(root, row):
    img = np.array(Image.open(root / row.image_path).convert("RGB"), dtype=np.uint8)
    label = _gray(root / row.mask_path).astype(np.uint8)
    valid = _gray(root / row.valid_mask_path)
    label = label.copy()
    label[valid == 0] = IGNORE
    return img, label


class RoiCropDataset(Dataset):
    """Random crops of the Train ROIs, all held in memory (about 3 GB for the 199 Train ROIs).

    Each item: pick an ROI with probability proportional to its labelled pixels (so every
    pixel is equally likely), then crop `crop` x `crop`. With probability `rare_frac` the
    crop is centred near a random in-situ / healthy-gland pixel instead, which plays the
    role of the patch-level rare-class sampler. ROIs smaller than the crop are padded with
    white image and ignore label, like the course patches.
    """

    def __init__(self, root, crop=1024, samples_per_epoch=1000, rare_frac=0.0, color_jitter=0.0,
                 max_rois=0):
        self.root, self.crop, self.n = Path(root), crop, samples_per_epoch
        self.rare_frac, self.color_jitter = rare_frac, color_jitter
        rois = pd.read_csv(self.root / "roi_manifest.csv", encoding="utf-8-sig")
        rois = rois[rois.split == "train"].reset_index(drop=True)
        if max_rois:
            rois = rois.iloc[:max_rois]
        self.imgs, self.labels, self.rare_pts, sizes = [], [], [], []
        for row in tqdm(list(rois.itertuples()), desc="loading train ROIs"):
            img, label = load_roi(self.root, row)
            self.imgs.append(img)
            self.labels.append(label)
            sizes.append(int((label != IGNORE).sum()))
            idx = np.flatnonzero((label == 2) | (label == 3))
            if len(idx) > 20000:                       # a sample of positions is enough
                idx = np.random.default_rng(0).choice(idx, 20000, replace=False)
            self.rare_pts.append(idx.astype(np.int64))
        sizes = np.array(sizes, dtype=np.float64)
        self.p_all = sizes / sizes.sum()
        has_rare = np.array([len(r) > 0 for r in self.rare_pts])
        self.p_rare = np.where(has_rare, sizes, 0.0)
        self.p_rare = self.p_rare / self.p_rare.sum() if self.p_rare.sum() > 0 else None
        print(f"train ROIs: {len(self.imgs)}  ({has_rare.sum()} contain in-situ or healthy gland)  "
              f"crop {crop}  samples/epoch {samples_per_epoch}  rare_frac {rare_frac}")

    def __len__(self):
        return self.n

    def _crop(self, img, label, cy, cx):
        c = self.crop
        h, w = label.shape
        out_img = np.full((c, c, 3), 255, np.uint8)
        out_lab = np.full((c, c), IGNORE, np.uint8)
        y0 = int(np.clip(cy - c // 2, 0, max(h - c, 0)))
        x0 = int(np.clip(cx - c // 2, 0, max(w - c, 0)))
        ch, cw = min(c, h - y0), min(c, w - x0)
        out_img[:ch, :cw] = img[y0:y0 + ch, x0:x0 + cw]
        out_lab[:ch, :cw] = label[y0:y0 + ch, x0:x0 + cw]
        return out_img, out_lab

    def __getitem__(self, i):
        rng = np.random
        rare = self.p_rare is not None and rng.rand() < self.rare_frac
        k = rng.choice(len(self.imgs), p=self.p_rare if rare else self.p_all)
        img, label = self.imgs[k], self.labels[k]
        h, w = label.shape
        if rare:
            pos = self.rare_pts[k][rng.randint(len(self.rare_pts[k]))]
            j = self.crop // 4                           # keep the rare pixel inside, not always centred
            cy, cx = pos // w + rng.randint(-j, j + 1), pos % w + rng.randint(-j, j + 1)
        else:
            cy, cx = rng.randint(h), rng.randint(w)
        img, label = self._crop(img, label, cy, cx)
        img, label = augment(img, label, self.color_jitter)
        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(label.astype(np.int64)), str(k)


def augment(img, label, color_jitter):
    """Same augmentation as PatchDataset: rot90 + flip, optional RGB colour jitter."""
    rng = np.random
    k = rng.randint(4)
    img, label = np.rot90(img, k), np.rot90(label, k)
    if rng.rand() < 0.5:
        img, label = img[:, ::-1], label[:, ::-1]
    if color_jitter > 0:
        j = color_jitter
        f = img.astype(np.float32)
        f = f * rng.uniform(1 - j, 1 + j, size=(1, 1, 3))
        mean = f.mean()
        f = (f - mean) * rng.uniform(1 - j, 1 + j) + mean
        f = f + rng.uniform(-j, j) * 255 * 0.5
        img = np.clip(f, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), np.ascontiguousarray(label)


class SlidingWindowValidator:
    """Scores a split's official patches from sliding-window predictions of its full ROIs.

    The ROI images and patch labels are read once and kept in memory.
    """

    def __init__(self, root, split="val", max_rois=0):
        self.root = Path(root)
        folder = SPLIT_FOLDER[split]
        rois = pd.read_csv(self.root / "roi_manifest.csv", encoding="utf-8-sig")
        rois = rois[rois.split == folder].reset_index(drop=True)
        if max_rois:
            rois = rois.iloc[:max_rois]
        patches = pd.read_csv(self.root / "patch_manifest.csv", encoding="utf-8-sig")
        patches = patches[patches.split == folder]
        self.items = []
        for row in tqdm(list(rois.itertuples()), desc=f"loading {split} ROIs"):
            img = np.array(Image.open(self.root / row.image_path).convert("RGB"), dtype=np.uint8)
            tiles = []
            for pt in patches[patches.roi_id == row.roi_id].itertuples():
                lab = _gray(self.root / pt.mask_path).astype(np.uint8).copy()
                lab[_gray(self.root / pt.valid_mask_path) == 0] = IGNORE
                tiles.append((pt.y, pt.x, pt.crop_height, pt.crop_width, pt.patch_size, lab))
            self.items.append((img, tiles))
        print(f"{split}: {len(self.items)} ROIs, {sum(len(t) for _, t in self.items)} patches")

    @torch.no_grad()
    def __call__(self, model, window, stride, batch_size, device):
        from predict_sw import gaussian_weight, predict_roi   # code/predict_sw.py
        model.eval()
        weight = gaussian_weight(window)
        cm = ConfusionMatrix()
        for img, tiles in tqdm(self.items, desc="val (sliding window)", leave=False):
            pred = predict_roi(model, img, window, stride, batch_size, weight, device, tta=False)
            for y, x, ch, cw, ps, lab in tiles:
                tile = np.full((ps, ps), IGNORE, np.uint8)
                tile[:ch, :cw] = pred[y:y + ch, x:x + cw]
                cm.update(tile, lab)
        return cm.compute()
