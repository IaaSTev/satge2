# stage2_refine/models/resnet34_fpn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models.detection.backbone_utils import resnet_fpn_backbone


class SmallFPNDecoder(nn.Module):
    """
    输入：FPN 多尺度特征 dict，key 常见为 ['0','1','2','3','pool']
    输出：全分辨率 logits (B, num_classes, H, W)
    """
    def __init__(self, in_channels_each=256, mid=128, num_classes=2):
        super().__init__()
        # 把每个尺度先压到较小通道，再融合
        self.reduce0 = nn.Conv2d(in_channels_each, mid, 1)
        self.reduce1 = nn.Conv2d(in_channels_each, mid, 1)
        self.reduce2 = nn.Conv2d(in_channels_each, mid, 1)
        self.reduce3 = nn.Conv2d(in_channels_each, mid, 1)

        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 4, mid, 3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(mid, num_classes, 1)

    def forward(self, feats: dict, out_hw):
        # FPN 输出分辨率：'0'最高（通常 1/4），'3'更低（1/32）
        f0 = feats["0"]
        f1 = feats["1"]
        f2 = feats["2"]
        f3 = feats["3"]

        # 先把所有特征对齐到 f0 的空间大小
        h0, w0 = f0.shape[-2:]
        r0 = self.reduce0(f0)
        r1 = F.interpolate(self.reduce1(f1), size=(h0, w0), mode="bilinear", align_corners=False)
        r2 = F.interpolate(self.reduce2(f2), size=(h0, w0), mode="bilinear", align_corners=False)
        r3 = F.interpolate(self.reduce3(f3), size=(h0, w0), mode="bilinear", align_corners=False)

        x = torch.cat([r0, r1, r2, r3], dim=1)
        x = self.fuse(x)
        x = self.head(x)  # (B, C, h0, w0)

        # 再上采样回输入 patch 的 H,W
        H, W = out_hw
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        return x


class ResNet34FPNStage2(nn.Module):
    """
    Stage2: ResNet34-FPN backbone + small decoder
    输入: (B,1,H,W) 或 (B,2,H,W)（以后你们要拼 stage1_prob 就是 2 通道）
    输出: (B,2,H,W) logits
    """
    def __init__(self, in_channels=1, num_classes=2, pretrained=True, trainable_layers=3):
        super().__init__()
        # torchvision 的 resnet_fpn_backbone 默认期待 3 通道输入
        # 我们用 forward 内做 channel 适配：1->3 / 2->3
        weights = "DEFAULT" if pretrained else None
        self.backbone = resnet_fpn_backbone(
            backbone_name="resnet34",
            weights=weights,
            trainable_layers=trainable_layers,  # 3: 只训练后几层更稳
        )
        self.decoder = SmallFPNDecoder(in_channels_each=256, mid=128, num_classes=num_classes)
        self.in_channels = in_channels

    def _to_3ch(self, x):
        # x: (B,C,H,W)
        if x.shape[1] == 3:
            return x
        if x.shape[1] == 1:
            return x.repeat(1, 3, 1, 1)
        if x.shape[1] == 2:
            # 2通道（img+prob）-> 3通道：简单做一个拼接
            # 第3通道用 img 通道（也可以用 prob，看你们想强调哪个）
            img = x[:, :1]
            prob = x[:, 1:2]
            return torch.cat([img, prob, img], dim=1)
        # 其他情况：用 1x1 投到3通道也行，但你们目前用不到
        raise ValueError(f"Unexpected input channels: {x.shape[1]}")

    def forward(self, x):
        H, W = x.shape[-2:]
        x3 = self._to_3ch(x)
        feats = self.backbone(x3)  # dict of feature maps
        logits = self.decoder(feats, out_hw=(H, W))
        return logits
