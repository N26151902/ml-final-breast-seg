"""Stitch patch predictions back into full ROIs and draw image / label / prediction figures.

Uses patch_manifest.csv (x, y, crop_width, crop_height per patch) so padding added at the
right / bottom edge is dropped. Outputs, next to the prediction folder:
  roi_<split>/masks/<roi_id>.png      stitched prediction (0-3, 255 outside the ROI)
  roi_<split>/figures/<roi_id>.png    image | label | prediction | error map
  roi_<split>/roi_metrics.csv         per-ROI IoU / Dice, sorted to find success and failure cases

Example:
  python stitch.py --data-root D:/ML_Final/Dataset/TIGER_4class_student --split test \
      --pred D:/ML_Final/runs/baseline/pred_test
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image
from tqdm import tqdm

from seg.data import CLASS_NAMES, IGNORE, NUM_CLASSES
from seg.metrics import ConfusionMatrix

Image.MAX_IMAGE_PIXELS = None
SPLIT_NAME = {"train": "train", "val": "validation", "test": "test"}
# colours follow the course slides: other = light grey, invasive = red, in-situ = blue, healthy = green
PALETTE = np.array([[235, 238, 240], [214, 39, 80], [38, 110, 220], [20, 150, 80]], dtype=np.uint8)
IGNORE_RGB = np.array([40, 40, 40], dtype=np.uint8)


def colorize(mask):
    out = np.empty(mask.shape + (3,), np.uint8)
    out[:] = IGNORE_RGB
    for c in range(NUM_CLASSES):
        out[mask == c] = PALETTE[c]
    return out


def error_map(label, pred):
    out = np.empty(label.shape + (3,), np.uint8)
    out[:] = IGNORE_RGB
    valid = label != IGNORE
    out[valid & (label == pred)] = (230, 230, 230)
    out[valid & (label != pred)] = (230, 120, 0)
    return out


def shrink(arr, max_side, nearest):
    h, w = arr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return arr
    size = (max(1, int(w * s)), max(1, int(h * s)))
    return np.array(Image.fromarray(arr).resize(size, Image.NEAREST if nearest else Image.BILINEAR))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--pred", required=True, help="folder of predicted patch PNGs (output of predict.py)")
    p.add_argument("--out", default=None, help="default: <pred parent>/roi_<split>")
    p.add_argument("--fig-max-side", type=int, default=1200)
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()

    root, split = Path(args.data_root), SPLIT_NAME[args.split]
    patches = pd.read_csv(root / "patch_manifest.csv")
    rois = pd.read_csv(root / "roi_manifest.csv")
    patches, rois = patches[patches.split == split], rois[rois.split == split]
    out = Path(args.out or Path(args.pred).parent / f"roi_{args.split}")
    (out / "masks").mkdir(parents=True, exist_ok=True)
    if not args.no_figures:
        (out / "figures").mkdir(exist_ok=True)

    rows = []
    for roi in tqdm(rois.itertuples(), total=len(rois), desc=f"stitch {split}"):
        canvas = np.full((roi.height, roi.width), IGNORE, np.uint8)
        for pt in patches[patches.roi_id == roi.roi_id].itertuples():
            pr = np.array(Image.open(Path(args.pred) / f"{pt.patch_id}.png"))
            canvas[pt.y:pt.y + pt.crop_height, pt.x:pt.x + pt.crop_width] = pr[:pt.crop_height, :pt.crop_width]
        label = np.array(Image.open(root / roi.mask_path))
        valid = np.array(Image.open(root / roi.valid_mask_path))
        label = label.copy(); label[valid == 0] = IGNORE
        canvas[valid == 0] = IGNORE
        Image.fromarray(canvas, mode="L").save(out / "masks" / f"{roi.roi_id}.png")

        cm = ConfusionMatrix(); cm.update(canvas, label)
        res = cm.compute()
        row = {"roi_id": roi.roi_id, "patient_id": roi.patient_id, "source": roi.source,
               "width": roi.width, "height": roi.height, "mIoU": res["mIoU"], "pixel_acc": res["pixel_acc"]}
        for c in CLASS_NAMES:
            row[f"IoU_{c}"], row[f"Dice_{c}"] = res[f"IoU_{c}"], res[f"Dice_{c}"]
        rows.append(row)

        if not args.no_figures:
            img = np.array(Image.open(root / roi.image_path).convert("RGB"))
            panels = [shrink(img, args.fig_max_side, False), shrink(colorize(label), args.fig_max_side, True),
                      shrink(colorize(canvas), args.fig_max_side, True),
                      shrink(error_map(label, canvas), args.fig_max_side, True)]
            titles = ["Image", "Ground truth", "Prediction", "Errors (orange = wrong)"]
            h, w = panels[0].shape[:2]
            fig, axes = plt.subplots(1, 4, figsize=(4 * 4.2, 4.2 * h / w + 0.9))
            for ax, im, t in zip(axes, panels, titles):
                ax.imshow(im); ax.set_title(t, fontsize=11); ax.axis("off")
            fig.suptitle(f"{roi.roi_id} ({roi.source})   mIoU {res['mIoU']:.3f}   "
                         + "  ".join(f"{c} {res['IoU_' + c]:.2f}" for c in CLASS_NAMES), fontsize=11)
            fig.legend(handles=[Patch(color=PALETTE[i] / 255, label=CLASS_NAMES[i]) for i in range(NUM_CLASSES)]
                       + [Patch(color=IGNORE_RGB / 255, label="ignore")], loc="lower center", ncol=5, fontsize=9)
            fig.tight_layout(rect=(0, 0.06, 1, 0.94))
            fig.savefig(out / "figures" / f"{roi.roi_id}.png", dpi=110)
            plt.close(fig)

    df = pd.DataFrame(rows).sort_values("mIoU")
    df.to_csv(out / "roi_metrics.csv", index=False, float_format="%.4f")
    print(f"stitched {len(df)} ROIs -> {out}")
    print("worst ROIs:\n", df.head(5)[["roi_id", "source", "mIoU"]].to_string(index=False))
    print("best ROIs:\n", df.tail(5)[["roi_id", "source", "mIoU"]].to_string(index=False))


if __name__ == "__main__":
    main()
