# infer_merge.py
import numpy as np
import torch
import torch.nn.functional as F

from utils import crop_with_pad, make_weight_map


@torch.no_grad()
def infer_full_image_from_patches(
    model,
    img: np.ndarray,                      # (H,W) float in [0,1]
    coords_list,                          # [(y1,y2,x1,x2), ...]
    patch_size: int,
    device: torch.device,
    fusion: str = "mean",                 # "mean" or "weighted"
) -> np.ndarray:
    """
    Returns:
      prob_full: (H,W) float in [0,1]
    """
    H, W = img.shape
    prob_acc = np.zeros((H, W), dtype=np.float32)
    cnt_acc = np.zeros((H, W), dtype=np.float32)

    if fusion == "weighted":
        w_patch = make_weight_map(patch_size)  # (P,P)
    else:
        w_patch = np.ones((patch_size, patch_size), dtype=np.float32)

    for (y1, y2, x1, x2) in coords_list:
        img_patch = crop_with_pad(img, y1, y2, x1, x2, pad_value=0).astype(np.float32)  # (P,P)
        x = torch.from_numpy(img_patch[None, None, ...]).to(device)  # (1,1,P,P)

        logits = model(x)  # (1,2,P,P)
        prob = torch.softmax(logits, dim=1)[:, 1:2]  # tumor prob (1,1,P,P)
        prob = prob.squeeze().detach().cpu().numpy().astype(np.float32)  # (P,P)

        # write back to full canvas (handle out-of-bounds)
        yy1, yy2 = max(0, y1), min(H, y2)
        xx1, xx2 = max(0, x1), min(W, x2)

        py1, py2 = yy1 - y1, yy2 - y1
        px1, px2 = xx1 - x1, xx2 - x1

        prob_acc[yy1:yy2, xx1:xx2] += prob[py1:py2, px1:px2] * w_patch[py1:py2, px1:px2]
        cnt_acc[yy1:yy2, xx1:xx2] += w_patch[py1:py2, px1:px2]

    prob_full = prob_acc / np.maximum(cnt_acc, 1e-6)
    return prob_full
