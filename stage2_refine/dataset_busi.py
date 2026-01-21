# dataset_busi.py
import os
import glob
import random
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils import crop_with_pad


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return img


def norm_img(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.astype(np.float32) / 255.0


def bin_mask(mask_u8: np.ndarray) -> np.ndarray:
    return (mask_u8 > 0).astype(np.float32)


def img_to_mask_path(img_path: str) -> str:
    """
    Your naming:
      malignant (210).png
      malignant (210)_mask.png
    So: insert '_mask' before extension.
    """
    root, ext = os.path.splitext(img_path)
    return f"{root}_mask{ext}"


def scan_pairs_busi(
    data_root: str,
    classes: Tuple[str, ...] = ("benign", "malignant"),
) -> List[Tuple[str, str]]:
    """
    Scan data_root/{benign,malignant} for images and paired masks.
    Return list of (img_path, mask_path).
    """
    pairs: List[Tuple[str, str]] = []

    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        if not os.path.isdir(cls_dir):
            continue

        # all image files excluding *_mask.*
        files = []
        for ext in IMG_EXTS:
            files.extend(glob.glob(os.path.join(cls_dir, f"*{ext}")))
        files = sorted(files)

        for img_path in files:
            name = os.path.basename(img_path).lower()
            if "_mask" in name:
                continue
            mask_path = img_to_mask_path(img_path)
            if os.path.exists(mask_path):
                pairs.append((img_path, mask_path))

    if len(pairs) == 0:
        raise RuntimeError(
            f"No pairs found. Check data_root={data_root} and folder structure."
        )
    return pairs


def split_pairs(
    pairs: List[Tuple[str, str]],
    val_ratio: float = 0.2,
    seed: int = 2026,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    rng = random.Random(seed)
    pairs_shuf = pairs[:]
    rng.shuffle(pairs_shuf)
    n_val = int(round(len(pairs_shuf) * val_ratio))
    val_pairs = pairs_shuf[:n_val]
    train_pairs = pairs_shuf[n_val:]
    return train_pairs, val_pairs


class BUSIStage2Warmup(Dataset):
    """
    Patch-level dataset:
      - pairs: list of (img_path, mask_path)
      - coords_bank: list of coords list per image, coords=(y1,y2,x1,x2)
      - __getitem__ returns (img_patch, gt_patch, meta)
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        coords_bank: List[List[Tuple[int, int, int, int]]],
    ):
        assert len(pairs) == len(coords_bank), "pairs and coords_bank must align"
        self.pairs = pairs
        self.coords_bank = coords_bank

        self.flat_index: List[Tuple[int, int]] = []
        for i, coords_list in enumerate(coords_bank):
            for j in range(len(coords_list)):
                self.flat_index.append((i, j))

        if len(self.flat_index) == 0:
            raise RuntimeError("coords_bank produced 0 patches. Check ROI sampling.")

    def __len__(self) -> int:
        return len(self.flat_index)

    def __getitem__(self, idx: int):
        img_i, coord_i = self.flat_index[idx]
        img_path, mask_path = self.pairs[img_i]
        y1, y2, x1, x2 = self.coords_bank[img_i][coord_i]

        img = norm_img(read_gray(img_path))
        gt = bin_mask(read_gray(mask_path))

        img_patch = crop_with_pad(img, y1, y2, x1, x2, pad_value=0).astype(np.float32)
        gt_patch = crop_with_pad(gt, y1, y2, x1, x2, pad_value=0).astype(np.float32)

        # to torch: (1,H,W)
        img_patch = torch.from_numpy(img_patch[None, ...])
        gt_patch = torch.from_numpy(gt_patch[None, ...])

        meta: Dict[str, Any] = {"img_path": img_path, "mask_path": mask_path, "coords": (y1, y2, x1, x2)}
        return img_patch, gt_patch, meta
