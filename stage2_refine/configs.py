from dataclasses import dataclass

@dataclass
class Cfg:
    # paths / split
    data_root: str = "/content/drive/MyDrive/datasets/Dataset_BUSI_with_GT"  # BUSI with GT root
    seed: int = 2026
    val_ratio: float = 0.2

    # ROI warm-up (GT band)
    patch_size: int = 256
    band_r: int = 12
    patches_per_image: int = 48
    min_center_dist: int = 24

    # patch type control (optional filtering)
    keep_boundary_ratio: float = 0.75
    allow_easy_bg_ratio: float = 0.15
    allow_easy_fg_ratio: float = 0.10

    # model
    model_name: str = "segformer_b0"  # "segformer_b0" or "unet_small"
    in_channels: int = 1  # later: 2 (img + stage1_prob)

    # train
    device: str = "cuda"  # "cpu" if no GPU
    batch_size: int = 16
    num_epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2

    # inference merge
    fusion: str = "mean"  # "mean" or "weighted"
    threshold: float = 0.5

    # outputs
    out_dir: str = "./outputs_stage2"

