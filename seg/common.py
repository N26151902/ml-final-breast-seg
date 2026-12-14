"""Shared helpers: dataset paths and model construction.

Dataset folders are given as path templates so the code does not hard-code the
dataset layout. `{root}` is --data-root and `{split}` is train / val / test.
Override the templates on the command line if the provided layout differs.
"""
import os

import segmentation_models_pytorch as smp

from .data import NUM_CLASSES

# Layout of the course package TIGER_4class_student (v5); --data-root points at that folder.
DEFAULT_LAYOUT = {
    "img": "{root}/patches/{split}/images",
    "label": "{root}/patches/{split}/masks",
    "valid": "{root}/patches/{split}/valid_masks",
    "list": "{root}/{split}_patch_ids.txt",  # official fixed split list; "" = every image in the folder
}


def add_data_args(p):
    p.add_argument("--data-root", required=True)
    p.add_argument("--img-tpl", default=DEFAULT_LAYOUT["img"])
    p.add_argument("--label-tpl", default=DEFAULT_LAYOUT["label"])
    p.add_argument("--valid-tpl", default=DEFAULT_LAYOUT["valid"])
    p.add_argument("--list-tpl", default=DEFAULT_LAYOUT["list"])
    p.add_argument("--split-names", default="train,validation,test",
                   help="folder names used for train,val,test")


def split_paths(args, split):
    name = dict(zip(["train", "val", "test"], args.split_names.split(",")))[split]
    f = lambda tpl: tpl.format(root=args.data_root, split=name) if tpl else None
    return {"img": f(args.img_tpl), "label": f(args.label_tpl),
            "valid": f(args.valid_tpl), "list": f(args.list_tpl)}


def default_out_dir():
    """Kaggle -> /kaggle/working/runs, Colab -> Google Drive, local -> D:/ML_Final/runs."""
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/runs"
    if os.path.isdir("/content/drive/MyDrive"):
        return "/content/drive/MyDrive/ML_Final/runs"
    if os.path.isdir("/content"):
        return "/content/runs"
    return "D:/ML_Final/runs"


def add_model_args(p):
    p.add_argument("--arch", default="Unet",
                   help="smp architecture: Unet, UnetPlusPlus, FPN, DeepLabV3Plus, Segformer, ...")
    p.add_argument("--encoder", default="resnet34",
                   help="smp encoder: resnet34, resnet50, efficientnet-b2, mit_b1, ...")
    p.add_argument("--encoder-weights", default="imagenet")


def build_model(arch, encoder, encoder_weights="imagenet"):
    return smp.create_model(arch=arch, encoder_name=encoder,
                            encoder_weights=encoder_weights or None, classes=NUM_CLASSES)
