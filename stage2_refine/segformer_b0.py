# models/segformer_b0.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class SegFormerB0Stage2(nn.Module):
    def __init__(
        self,
        pretrained_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels: int = 2,
    ):
        super().__init__()
        self.net = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,  # allow replacing head with 2-class head
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,1,H,W) grayscale OR (B,3,H,W)
        returns logits: (B,2,H,W)
        """
        if x.dim() != 4:
            raise ValueError(f"Expected x as (B,C,H,W), got {x.shape}")

        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)  # grayscale -> fake RGB for pretrained backbone

        out = self.net(pixel_values=x)
        logits = out.logits  # (B,2,h,w) maybe not same spatial size

        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )

        return logits
