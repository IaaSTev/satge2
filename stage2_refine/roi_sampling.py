# roi_sampling.py
from typing import List, Tuple
import numpy as np
import cv2


def mask_to_band(gt_mask01: np.ndarray, r: int) -> np.ndarray:
    """
    gt_mask01: (H,W) with values {0,1}
    return: band mask (H,W) bool, thicker when r larger
    """
    gt = (gt_mask01 > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dil = cv2.dilate(gt, k, iterations=1)
    ero = cv2.erode(gt, k, iterations=1)
    band = (dil != ero)  # morphological gradient (thick)
    return band


def sample_centers(
    band: np.ndarray,
    num: int,
    min_dist: int,
) -> List[Tuple[int, int]]:
    """
    Sample (cy,cx) from True pixels in band with a simple min distance constraint.
    """
    ys, xs = np.where(band)
    if len(ys) == 0:
        return []

    order = np.random.permutation(len(ys))
    centers: List[Tuple[int, int]] = []

    for idx in order:
        cy, cx = int(ys[idx]), int(xs[idx])
        ok = True
        for py, px in centers:
            if (cy - py) ** 2 + (cx - px) ** 2 < (min_dist ** 2):
                ok = False
                break
        if ok:
            centers.append((cy, cx))
        if len(centers) >= num:
            break

    return centers


def centers_to_coords(
    centers: List[Tuple[int, int]],
    patch_size: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Convert centers to (y1,y2,x1,x2) coords for cropping.
    Allow out-of-bounds; crop_with_pad will handle padding.
    """
    P = patch_size
    half = P // 2
    coords = []
    for cy, cx in centers:
        y1, y2 = cy - half, cy - half + P
        x1, x2 = cx - half, cx - half + P
        coords.append((y1, y2, x1, x2))
    return coords


def build_coords_bank_from_gt(
    gt_masks01: List[np.ndarray],
    patch_size: int,
    band_r: int,
    patches_per_image: int,
    min_center_dist: int,
) -> List[List[Tuple[int, int, int, int]]]:
    """
    Input: list of gt masks (each is 0/1 array HxW)
    Output: coords_bank, where coords_bank[i] is list of coords for image i
    """
    coords_bank: List[List[Tuple[int, int, int, int]]] = []

    for gt in gt_masks01:
        band = mask_to_band(gt, band_r)
        centers = sample_centers(band, patches_per_image, min_center_dist)
        coords = centers_to_coords(centers, patch_size)
        coords_bank.append(coords)

    return coords_bank
