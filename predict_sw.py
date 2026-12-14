"""Sliding-window inference on the full ROIs, cut back into the course's 512x512 patches.

predict.py predicts each patch on its own, so the model sees nothing across patch borders
and the stitched ROI shows seams along the patch grid. Here each ROI is scanned with
overlapping windows (default 512 px, stride 256). Each window's softmax is weighted by a
Gaussian that is highest in the window centre, and the weighted probabilities are summed.
Every pixel is then decided mainly by windows in which it lies near the centre. The ROI
prediction is cut back into the official patches (same names, 512x512, 255 outside the
valid mask), so evaluate.py and stitch.py work on the output unchanged.

The output goes in a separate folder so it does not overwrite predict.py results:
  <ckpt folder>/sw/pred_<split>   -> evaluate.py writes sw/metrics_<split>.json,
                                     stitch.py writes sw/roi_<split>/

Example:
  python predict_sw.py --data-root D:/ML_Final/Dataset/TIGER_4class_student --ckpt D:/ML_Final/runs/baseline/best.pt --split val
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from seg.common import build_model
from seg.data import IGNORE, MEAN, NUM_CLASSES, STD

SPLIT_FOLDER = {"train": "train", "val": "validation", "test": "test"}


def gaussian_weight(win, sigma_scale=0.125):
    """2-D Gaussian (nnU-Net style), max 1 in the centre, never exactly 0."""
    c = (win - 1) / 2
    ax = np.exp(-((np.arange(win) - c) ** 2) / (2 * (win * sigma_scale) ** 2))
    w = np.outer(ax, ax)
    w = np.maximum(w / w.max(), 1e-3)
    return torch.from_numpy(w.astype(np.float32))


def starts(length, win, stride):
    """Window start positions covering [0, length); the last window touches the end."""
    if length <= win:
        return [0]
    s = list(range(0, length - win + 1, stride))
    if s[-1] != length - win:
        s.append(length - win)
    return s


def load_rgb(path):
    img = np.array(Image.open(path))
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    return img[..., :3]


@torch.no_grad()
def predict_roi(model, img, win, stride, batch_size, weight, device, tta):
    h, w = img.shape[:2]
    ph, pw = max(h, win), max(w, win)
    padded = np.full((ph, pw, 3), 255, np.uint8)        # white padding, as in the course patches
    padded[:h, :w] = img
    x = torch.from_numpy(((padded.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))

    acc = torch.zeros((NUM_CLASSES, ph, pw), device=device)
    norm = torch.zeros((ph, pw), device=device)
    wgt = weight.to(device)
    coords = [(y, xx) for y in starts(ph, win, stride) for xx in starts(pw, win, stride)]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = torch.stack([x[:, y:y + win, xx:xx + win] for y, xx in chunk]).to(device)
        with torch.autocast("cuda", enabled=device == "cuda"):
            prob = model(batch).float().softmax(1)
            if tta:
                prob += model(batch.flip(-1)).float().softmax(1).flip(-1)
                prob += model(batch.flip(-2)).float().softmax(1).flip(-2)
        for (y, xx), pr in zip(chunk, prob):
            acc[:, y:y + win, xx:xx + win] += pr * wgt
            norm[y:y + win, xx:xx + win] += wgt
    pred = (acc / norm).argmax(0).cpu().numpy().astype(np.uint8)
    return pred[:h, :w]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--out", default=None, help="default: <ckpt folder>/sw/pred_<split>")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tta", action="store_true", help="also average over horizontal / vertical flips")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = build_model(ck["arch"], ck["encoder"], encoder_weights=None).to(device).eval()
    model.load_state_dict(ck["model"])

    root = Path(args.data_root)
    folder = SPLIT_FOLDER[args.split]
    rois = pd.read_csv(root / "roi_manifest.csv", encoding="utf-8-sig")
    rois = rois[rois.split == folder]
    patches = pd.read_csv(root / "patch_manifest.csv", encoding="utf-8-sig")
    patches = patches[patches.split == folder]
    out = Path(args.out or Path(args.ckpt).parent / "sw" / f"pred_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    weight = gaussian_weight(args.window)

    n = 0
    for roi in tqdm(list(rois.itertuples()), desc=f"sliding window {args.split}"):
        img = load_rgb(root / roi.image_path)
        pred = predict_roi(model, img, args.window, args.stride, args.batch_size, weight, device, args.tta)
        for pt in patches[patches.roi_id == roi.roi_id].itertuples():
            tile = np.full((pt.patch_size, pt.patch_size), IGNORE, np.uint8)
            tile[:pt.crop_height, :pt.crop_width] = pred[pt.y:pt.y + pt.crop_height, pt.x:pt.x + pt.crop_width]
            valid = np.array(Image.open(root / pt.valid_mask_path))
            if valid.ndim == 3:
                valid = valid[..., 0]
            tile[valid == 0] = IGNORE
            Image.fromarray(tile, mode="L").save(out / f"{pt.patch_id}.png")
            n += 1
    print(f"wrote {n} predictions to {out}")


if __name__ == "__main__":
    main()
