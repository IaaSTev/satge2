# debug_vis.py
import os
import random
import numpy as np
import cv2

from roi_sampling import mask_to_band


def draw_debug(
    img_u8: np.ndarray,              # (H,W) uint8
    gt_mask01: np.ndarray,           # (H,W) 0/1 float or int
    coords_list,
    band_r: int,
    out_path: str,
    max_boxes: int = 30,
):
    """
    Save an image showing:
      - original image (gray)
      - boundary band overlay (red-ish)
      - sampled patch boxes (green)
    """
    img = img_u8.copy()
    H, W = img.shape
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    band = mask_to_band((gt_mask01 > 0).astype(np.uint8), band_r)
    # overlay band as red
    vis[band] = (0, 0, 255)

    # draw some boxes
    coords_show = coords_list
    if len(coords_show) > max_boxes:
        coords_show = random.sample(coords_show, max_boxes)

    for (y1, y2, x1, x2) in coords_show:
        # clip for drawing
        yy1, yy2 = max(0, y1), min(H - 1, y2)
        xx1, xx2 = max(0, x1), min(W - 1, x2)
        cv2.rectangle(vis, (xx1, yy1), (xx2, yy2), (0, 255, 0), 1)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, vis)
