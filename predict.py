"""Predict every patch of a split and write one single-channel 512x512 PNG per patch,
with the same file name as the input patch. Valid pixels get 0/1/2/3; pixels outside the
valid mask get 255.

Example:
  python predict.py --data-root D:/ML_Final/Dataset --ckpt D:/ML_Final/runs/baseline_unet_r34/best.pt --split val
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from seg.common import add_data_args, build_model, split_paths
from seg.data import IGNORE, PatchDataset, _find, read_names


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val", "test", "train"])
    p.add_argument("--out", default=None, help="default: <ckpt folder>/pred_<split>")
    p.add_argument("--tta", action="store_true", help="average over horizontal / vertical flips")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = build_model(ck["arch"], ck["encoder"], encoder_weights=None).to(device).eval()
    model.load_state_dict(ck["model"])

    sp = split_paths(args, args.split)
    names = read_names(sp["list"], sp["img"])
    ds = PatchDataset(sp["img"], None, None, names)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)
    out = Path(args.out or Path(args.ckpt).parent / f"pred_{args.split}")
    out.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for img, _, stems in tqdm(dl, desc=f"predict {args.split}"):
            img = img.to(device)
            with torch.autocast("cuda", enabled=device == "cuda"):
                prob = model(img).float().softmax(1)
                if args.tta:
                    prob += model(img.flip(-1)).float().softmax(1).flip(-1)
                    prob += model(img.flip(-2)).float().softmax(1).flip(-2)
            pred = prob.argmax(1).cpu().numpy().astype(np.uint8)
            for stem, pr in zip(stems, pred):
                if sp["valid"]:
                    valid = np.array(Image.open(_find(sp["valid"], stem)))
                    if valid.ndim == 3:
                        valid = valid[..., 0]
                    pr[valid == 0] = IGNORE
                Image.fromarray(pr, mode="L").save(out / f"{stem}.png")
    print(f"wrote {len(names)} predictions to {out}")


if __name__ == "__main__":
    main()
