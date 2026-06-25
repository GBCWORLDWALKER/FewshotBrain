from __future__ import annotations

import torch
import torch.nn as nn


class DinoConvNeXt(nn.Module):
    def __init__(
        self,
        repo_or_dir: str,
        model_name: str,
        weight_path: str | None = None,
        map_location: str = "cpu",
        fine_tune: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = torch.hub.load(repo_or_dir=repo_or_dir, model=model_name, source="local", pretrained=False)
        if weight_path:
            state = torch.load(weight_path, map_location=map_location)
            self.backbone.load_state_dict(state, strict=True)
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d) and module.padding[0] > 0 and module.padding_mode == "zeros":
                module.padding_mode = "reflect"
        for param in self.backbone.parameters():
            param.requires_grad = fine_tune

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        feats = []
        x = self.backbone.downsample_layers[0](x)
        for i, stage in enumerate(self.backbone.stages):
            x = stage(x)
            feats.append(x)
            if i < len(self.backbone.stages) - 1:
                x = self.backbone.downsample_layers[i + 1](x)
        return feats[:4]
