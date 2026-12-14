"""Evaluate a folder of predicted PNGs against the ground-truth labels of a split.

Pixels with label 255 or valid mask 0 are excluded. Reports dataset-level per-class
IoU / Dice / precision / recall, mIoU, mDice, pixel accuracy and the confusion matrix.

Example:
  python evaluate.py --data-root D:/ML_Final/Dataset --split val --pred D:/ML_Final/runs/baseline_unet_r34/pred_val
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from seg.common import add_data_args, split_paths
from seg.data import CLASS_NAMES, load_label, read_names
from seg.metrics import ConfusionMatrix


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--pred", required=True, help="folder of predicted PNGs")
    args = p.parse_args()

    sp = split_paths(args, args.split)
    names = read_names(sp["list"], sp["img"])
    cm = ConfusionMatrix()
    for stem in tqdm(names, desc=f"evaluate {args.split}"):
        label = load_label(sp["label"], sp["valid"], stem)
        pred = np.array(Image.open(Path(args.pred) / f"{stem}.png"))
        cm.update(pred, label)

    res = cm.compute()
    res["confusion_matrix"] = cm.mat.tolist()
    res["split"], res["num_patches"] = args.split, len(names)
    out = Path(args.pred).parent / f"metrics_{args.split}.json"
    out.write_text(json.dumps(res, indent=2))

    print(f"\n[{args.split}] mIoU {res['mIoU']:.4f}  mDice {res['mDice']:.4f}  pixel acc {res['pixel_acc']:.4f}")
    print(f"{'class':<15}{'IoU':>8}{'Dice':>8}{'Prec':>8}{'Recall':>8}")
    for c in CLASS_NAMES:
        print(f"{c:<15}{res['IoU_' + c]:>8.4f}{res['Dice_' + c]:>8.4f}{res['Prec_' + c]:>8.4f}{res['Rec_' + c]:>8.4f}")
    print("confusion matrix (rows = label, cols = prediction):")
    print(cm.mat)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
