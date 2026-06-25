from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.upsample(x))


class WeakDecoderTrunk(nn.Module):
    def __init__(self, in_channels: int = 768, decoder_channels: list[int] | None = None, final_scale: int = 1) -> None:
        super().__init__()
        decoder_channels = decoder_channels or [256, 128, 64]
        blocks = []
        current = in_channels
        for out_ch in decoder_channels:
            blocks.append(SimpleDecoderBlock(current, out_ch))
            current = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = current
        self.final_scale = final_scale
        self.final_upsample = nn.Upsample(scale_factor=final_scale, mode="bilinear", align_corners=True) if final_scale > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        if self.final_upsample is not None:
            x = self.final_upsample(x)
        return x


class FPNNeck(nn.Module):
    def __init__(self, encoder_channels: list[int], fpn_out_channels: int = 256) -> None:
        super().__init__()
        self.lateral_convs = nn.ModuleList([nn.Conv2d(in_ch, fpn_out_channels, 1) for in_ch in encoder_channels])
        self.output_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_out_channels, fpn_out_channels, 3, padding=1, bias=False, padding_mode="reflect"),
                    nn.BatchNorm2d(fpn_out_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in encoder_channels
            ]
        )

    def forward(self, encoder_features: list[torch.Tensor]) -> torch.Tensor:
        laterals = [conv(feat) for feat, conv in zip(encoder_features, self.lateral_convs)]
        p = laterals[-1]
        results = [self.output_convs[-1](p)]
        for i in range(len(laterals) - 2, -1, -1):
            lat = laterals[i]
            p = lat + F.interpolate(p, size=lat.shape[2:], mode="bilinear", align_corners=True)
            results.append(self.output_convs[i](p))
        return results[-1]


class SegmentationHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiTaskSlicePredictionModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        fpn_neck: nn.Module,
        decoder: nn.Module,
        atlas_config: Dict[str, int],
        recon_channels: int = 7,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.fpn_neck = fpn_neck
        self.decoder_trunk = decoder
        decoder_dim = self.decoder_trunk.out_channels
        self.recon_head = nn.Conv2d(decoder_dim, recon_channels, kernel_size=1)
        self.seg_heads = nn.ModuleDict({atlas_name: SegmentationHead(decoder_dim, n_cls) for atlas_name, n_cls in atlas_config.items()})

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        feats_list = self.encoder(x)
        fused_feats = self.fpn_neck(feats_list)
        decoder_feats = self.decoder_trunk(fused_feats)
        pred_recon = self.recon_head(decoder_feats)
        seg_outputs = {name: head(decoder_feats) for name, head in self.seg_heads.items()}
        return pred_recon, seg_outputs


class UNetUpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ConvNeXtUNet(nn.Module):
    def __init__(self, encoder: nn.Module, encoder_channels: list[int] | None = None, num_classes: int = 2) -> None:
        super().__init__()
        encoder_channels = encoder_channels or [128, 256, 512, 1024]
        self.encoder = encoder
        self.up4 = UNetUpBlock(encoder_channels[3], encoder_channels[2], 512)
        self.up3 = UNetUpBlock(512, encoder_channels[1], 256)
        self.up2 = UNetUpBlock(256, encoder_channels[0], 128)
        self.up1 = UNetUpBlock(128, 0, 64)
        self.up0 = UNetUpBlock(64, 0, 64)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4 = self.encoder(x)[:4]
        d4 = self.up4(f4, f3)
        d3 = self.up3(d4, f2)
        d2 = self.up2(d3, f1)
        d1 = self.up1(d2)
        d0 = self.up0(d1)
        return self.final_conv(d0)
