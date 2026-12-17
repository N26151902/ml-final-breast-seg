"""Train a 4-class segmentation model on the provided 512x512 patches.

Train split = training, Validation split = model / checkpoint selection.
The test split is never touched here.

Example (baseline):
  python train.py --data-root D:/ML_Final/Dataset --exp baseline_unet_r34
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from seg.common import add_data_args, add_model_args, build_model, default_out_dir, split_paths
from seg.data import NUM_CLASSES, PatchDataset, class_pixel_counts, read_names
from seg.losses import SegLoss
from seg.metrics import ConfusionMatrix
from seg.roi import RoiCropDataset, SlidingWindowValidator


def parse_args():
    p = argparse.ArgumentParser()
    add_data_args(p)
    add_model_args(p)
    p.add_argument("--exp", required=True, help="experiment name (output sub-folder)")
    p.add_argument("--out-dir", default=default_out_dir())
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--crop", type=int, default=0, help="random crop size for training; 0 = full 512")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", default="ce", choices=["ce", "wce", "ce_dice", "wce_dice"])
    p.add_argument("--sampler", default="none", choices=["none", "rare"],
                   help="rare = oversample patches that contain in-situ / healthy-gland pixels")
    p.add_argument("--rare-factor", type=float, default=4.0)
    p.add_argument("--color-jitter", type=float, default=0.0, help="RGB colour jitter strength (mimics H&E stain variation), e.g. 0.1")
    p.add_argument("--patience", type=int, default=10, help="early stop after N epochs without val mIoU gain; 0 = off")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true", help="continue from <out>/<exp>/last.pt")
    p.add_argument("--max-train-batches", type=int, default=0, help="debug: limit batches per epoch")
    p.add_argument("--seed", type=int, default=42)
    # training on large random crops of the full Train ROIs (instead of the 512 patches)
    p.add_argument("--roi-crop", type=int, default=0,
                   help="train on random NxN crops of the Train ROIs, e.g. 1024; 0 = use the patches")
    p.add_argument("--roi-rare-frac", type=float, default=0.0,
                   help="share of ROI crops centred near an in-situ / healthy-gland pixel")
    p.add_argument("--samples-per-epoch", type=int, default=0,
                   help="ROI crops per epoch; 0 = same pixel count as one pass over the Train patches")
    p.add_argument("--debug-rois", type=int, default=0, help="debug: load only the first N ROIs")
    # validation: per patch (default) or sliding window over the Validation ROIs
    p.add_argument("--val-mode", default="patch", choices=["patch", "sw"])
    p.add_argument("--val-window", type=int, default=512)
    p.add_argument("--val-stride", type=int, default=256)
    return p.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    cm = ConfusionMatrix()
    for img, label, _ in tqdm(loader, desc="val", leave=False):
        img = img.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            pred = model(img).argmax(1)
        cm.update(pred, label)
    return cm.compute()


def main():
    args = parse_args()
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.no_amp
    out = Path(args.out_dir) / args.exp
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    tr, va = split_paths(args, "train"), split_paths(args, "val")
    tr_names = read_names(tr["list"], tr["img"])
    va_names = read_names(va["list"], va["img"])
    print(f"train patches: {len(tr_names)}  val patches: {len(va_names)}  device: {device}")

    # class statistics (cached) -> class weights and rare-class sampler
    stats_file = Path(args.out_dir) / "train_class_stats.npz"
    if stats_file.exists():
        s = np.load(stats_file)
        counts, present = s["counts"], s["present"]
    else:
        print("computing train class statistics ...")
        counts, present = class_pixel_counts(tr["label"], tr["valid"], tr_names)
        np.savez(stats_file, counts=counts, present=present)
    freq = counts / counts.sum()
    print("train pixel frequency:", np.round(freq, 4))
    # median-frequency balancing, clipped to avoid exploding weights
    w = np.clip(np.median(freq) / np.maximum(freq, 1e-8), 0.1, 10.0)
    class_weights = torch.tensor(w, dtype=torch.float32, device=device)
    print("class weights:", np.round(w, 3))

    val_ds = PatchDataset(va["img"], va["label"], va["valid"], va_names)
    if args.roi_crop:
        n_samples = args.samples_per_epoch or math.ceil(len(tr_names) * 512 * 512 / args.roi_crop ** 2)
        train_ds = RoiCropDataset(args.data_root, crop=args.roi_crop, samples_per_epoch=n_samples,
                                  rare_frac=args.roi_rare_frac, color_jitter=args.color_jitter,
                                  max_rois=args.debug_rois)
    else:
        train_ds = PatchDataset(tr["img"], tr["label"], tr["valid"], tr_names, train=True,
                                crop=args.crop or None, color_jitter=args.color_jitter)
    sw_val = (SlidingWindowValidator(args.data_root, "val", max_rois=args.debug_rois)
              if args.val_mode == "sw" else None)

    if args.roi_crop:
        sampler = None
    elif args.sampler == "rare":
        rare = present[:, 2] | present[:, 3]
        sw = np.where(rare, args.rare_factor, 1.0)
        sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)
        print(f"rare sampler: {rare.sum()} / {len(rare)} patches contain in-situ or healthy gland")
    else:
        sampler = None
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                          num_workers=args.workers, pin_memory=True, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    model = build_model(args.arch, args.encoder, args.encoder_weights).to(device)
    criterion = SegLoss(args.loss, NUM_CLASSES, class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = args.max_train_batches or len(train_dl)
    total, warm = args.epochs * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start, best, bad = 0, -1.0, 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"resumed from epoch {start}, best mIoU {best:.4f}")

    log_path = out / "log.csv"
    for epoch in range(start, args.epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        bar = tqdm(train_dl, desc=f"epoch {epoch + 1}/{args.epochs}", total=steps_per_epoch)
        for i, (img, label, _) in enumerate(bar):
            if args.max_train_batches and i >= args.max_train_batches:
                break
            img, label = img.to(device, non_blocking=True), label.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                loss = criterion(model(img), label)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item(); n += 1
            bar.set_postfix(loss=f"{run_loss / n:.4f}")

        if sw_val is not None:
            res = sw_val(model, args.val_window, args.val_stride, args.batch_size * 2, device)
        else:
            res = evaluate(model, val_dl, device, amp)
        row = {"epoch": epoch + 1, "train_loss": run_loss / max(n, 1), "lr": opt.param_groups[0]["lr"],
               "time_s": round(time.time() - t0, 1), **res}
        with open(log_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                wr.writeheader()
            wr.writerow(row)
        print(f"epoch {epoch + 1}: loss {row['train_loss']:.4f}  val mIoU {res['mIoU']:.4f}  "
              f"IoU [{res['IoU_other']:.3f} {res['IoU_invasive']:.3f} {res['IoU_in_situ']:.3f} "
              f"{res['IoU_healthy_gland']:.3f}]  {row['time_s']}s")

        if res["mIoU"] > best:
            best, bad = res["mIoU"], 0
            torch.save({"model": model.state_dict(), "arch": args.arch, "encoder": args.encoder,
                        "epoch": epoch + 1, "val": res}, out / "best.pt")
            print(f"  new best val mIoU {best:.4f} -> best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad}, out / "last.pt")
        if args.patience and bad >= args.patience:
            print(f"early stop: no improvement for {args.patience} epochs")
            break
    print(f"done. best val mIoU = {best:.4f}  ({out / 'best.pt'})")


if __name__ == "__main__":
    main()
