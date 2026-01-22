import os
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs import Cfg
from dataset_busi import scan_pairs_busi, split_pairs, read_gray, bin_mask, BUSIStage2Warmup
from roi_sampling import build_coords_bank_from_gt
from utils import dice_coeff

from segformer_b0 import SegFormerB0Stage2
from unet_small import UNetSmall
from resnet34_fpn import ResNet34FPNStage2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_one_epoch(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_dice = 0.0
    n = 0

    for img_patch, gt_patch, _meta in loader:
        img_patch = img_patch.to(device)                 # (B,1,H,W)
        gt = gt_patch.squeeze(1).long().to(device)       # (B,H,W) 0/1

        logits = model(img_patch)                        # (B,2,H,W)
        loss = ce(logits, gt)

        prob = torch.softmax(logits, dim=1)[:, 1:2]      # tumor prob (B,1,H,W)
        gt01 = gt_patch.to(device)                       # (B,1,H,W)
        d = dice_coeff(prob, gt01)

        b = img_patch.size(0)
        total_loss += loss.item() * b
        total_dice += d.item() * b
        n += b

    return total_loss / max(n, 1), total_dice / max(n, 1)


def build_model(cfg: Cfg, device):
    if cfg.model_name == "segformer_b0":
        # 如果你 SegFormerB0Stage2 支持 in_ch，可以改成 SegFormerB0Stage2(in_ch=cfg.in_channels)
        model = SegFormerB0Stage2().to(device)
        ckpt_name = "best_stage2_segformer_b0.pt"

    elif cfg.model_name == "unet_small":
        model = UNetSmall(in_ch=cfg.in_channels, num_classes=2, base=32).to(device)
        ckpt_name = "best_stage2_unet_small.pt"

    elif cfg.model_name == "resnet34_fpn":
        model = ResNet34FPNStage2(
            in_channels=cfg.in_channels,
            num_classes=2,
            pretrained=True,
            trainable_layers=3,
        ).to(device)
        ckpt_name = "best_stage2_resnet34_fpn.pt"

    else:
        raise ValueError(f"Unknown model_name: {cfg.model_name}")

    return model, ckpt_name


def main():
    cfg = Cfg()
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Model:", cfg.model_name)

    # 1) scan BUSI pairs (benign+malignant only)
    pairs = scan_pairs_busi(cfg.data_root, classes=("benign", "malignant"))
    train_pairs, val_pairs = split_pairs(pairs, val_ratio=cfg.val_ratio, seed=cfg.seed)
    print(f"Pairs: total={len(pairs)} train={len(train_pairs)} val={len(val_pairs)}")

    # 2) build coords_bank using GT band (warm-up)
    def build_bank_for(pairs_subset):
        gt_masks = []
        for _img_path, mask_path in pairs_subset:
            gt = bin_mask(read_gray(mask_path))
            gt_masks.append(gt)

        coords_bank = build_coords_bank_from_gt(
            gt_masks01=gt_masks,
            patch_size=cfg.patch_size,
            band_r=cfg.band_r,
            patches_per_image=cfg.patches_per_image,
            min_center_dist=cfg.min_center_dist,
        )
        return coords_bank

    train_coords = build_bank_for(train_pairs)
    val_coords = build_bank_for(val_pairs)

    # 3) datasets / loaders
    train_ds = BUSIStage2Warmup(train_pairs, train_coords)
    val_ds = BUSIStage2Warmup(val_pairs, val_coords)

    # T4 + patch256：batch 建议 4~8 更稳
    bs = min(cfg.batch_size, 8)

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True
    )

    # 4) model / optim
    model, ckpt_name = build_model(cfg, device)
    ce = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val = -1.0
    ckpt_path = os.path.join(cfg.out_dir, ckpt_name)

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        running_loss = 0.0
        n = 0

        for img_patch, gt_patch, _meta in train_loader:
            img_patch = img_patch.to(device)             # (B,1,H,W)
            gt = gt_patch.squeeze(1).long().to(device)   # (B,H,W)

            logits = model(img_patch)                    # (B,2,H,W)
            loss = ce(logits, gt)

            optim.zero_grad()
            loss.backward()
            optim.step()

            b = img_patch.size(0)
            running_loss += loss.item() * b
            n += b

        train_loss = running_loss / max(n, 1)
        val_loss, val_dice = eval_one_epoch(model, val_loader, device)

        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f}")

        # save best
        if val_dice > best_val:
            best_val = val_dice
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "best_val_dice": best_val, "model_name": cfg.model_name},
                ckpt_path
            )
            print(f"  saved best -> {ckpt_path} (best_val_dice={best_val:.4f})")


if __name__ == "__main__":
    main()





