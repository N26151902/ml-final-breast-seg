"""Patch dataset for 4-class pathology segmentation.

Label values: 0=other, 1=invasive tumor, 2=in-situ tumor, 3=healthy glands, 255=ignore.
Labels are kept as integers (never divided by 255). Pixels whose valid mask is 0
are also set to 255 so they are ignored by the loss and the metrics.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

NUM_CLASSES = 4
IGNORE = 255
CLASS_NAMES = ["other", "invasive", "in_situ", "healthy_gland"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def read_names(split_list=None, img_dir=None):
    """Patch stems from a split list file (one name per line) or from img_dir."""
    if split_list:
        names = []
        for line in Path(split_list).read_text(encoding="utf-8").splitlines():
            line = line.strip().split(",")[0]
            if line and not line.lower().startswith(("name", "file", "patch")):
                names.append(Path(line).stem)
        return names
    return sorted(p.stem for p in Path(img_dir).iterdir() if p.suffix.lower() in IMG_EXTS)


def _find(folder, stem):
    for ext in IMG_EXTS:
        p = Path(folder) / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{stem} not found in {folder}")


def load_label(label_dir, valid_dir, stem):
    label = np.array(Image.open(_find(label_dir, stem)), dtype=np.uint8)
    if label.ndim == 3:
        label = label[..., 0]
    if valid_dir:
        valid = np.array(Image.open(_find(valid_dir, stem)))
        if valid.ndim == 3:
            valid = valid[..., 0]
        label = label.copy()
        label[valid == 0] = IGNORE
    return label


class PatchDataset(Dataset):
    def __init__(self, img_dir, label_dir=None, valid_dir=None, names=None,
                 train=False, crop=None, color_jitter=0.0):
        self.img_dir, self.label_dir, self.valid_dir = img_dir, label_dir, valid_dir
        self.names = names if names is not None else read_names(img_dir=img_dir)
        self.train, self.crop, self.color_jitter = train, crop, color_jitter

    def __len__(self):
        return len(self.names)

    def load_image(self, stem):
        return np.array(Image.open(_find(self.img_dir, stem)).convert("RGB"), dtype=np.uint8)

    def __getitem__(self, i):
        stem = self.names[i]
        img = self.load_image(stem)
        label = (load_label(self.label_dir, self.valid_dir, stem) if self.label_dir
                 else np.full(img.shape[:2], IGNORE, np.uint8))
        if self.train:
            img, label = self._augment(img, label)
        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1).copy())
        return img, torch.from_numpy(label.astype(np.int64)), stem

    def _augment(self, img, label):
        rng = np.random
        if self.crop and self.crop < img.shape[0]:
            h, w = label.shape
            y, x = rng.randint(0, h - self.crop + 1), rng.randint(0, w - self.crop + 1)
            img = img[y:y + self.crop, x:x + self.crop]
            label = label[y:y + self.crop, x:x + self.crop]
        # geometric: flips + 90-degree rotations (applied identically to image and label)
        k = rng.randint(4)
        img, label = np.rot90(img, k), np.rot90(label, k)
        if rng.rand() < 0.5:
            img, label = img[:, ::-1], label[:, ::-1]
        # colour jitter in RGB space to mimic H&E stain variation (not a stain-space / HED augmentation):
        # per-channel scale and contrast by +-j, brightness shift by +-j/2 of the 0-255 range
        if self.color_jitter > 0:
            j = self.color_jitter
            f = img.astype(np.float32)
            f = f * rng.uniform(1 - j, 1 + j, size=(1, 1, 3))           # per-channel stain strength
            mean = f.mean()
            f = (f - mean) * rng.uniform(1 - j, 1 + j) + mean            # contrast
            f = f + rng.uniform(-j, j) * 255 * 0.5                      # brightness
            img = np.clip(f, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img), np.ascontiguousarray(label)


def class_pixel_counts(label_dir, valid_dir, names):
    """Pixel count per class over the given patches (ignores 255)."""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    present = np.zeros((len(names), NUM_CLASSES), dtype=bool)
    for i, stem in enumerate(names):
        lab = load_label(label_dir, valid_dir, stem)
        c = np.bincount(lab[lab != IGNORE].ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
        counts += c
        present[i] = c > 0
    return counts, present
