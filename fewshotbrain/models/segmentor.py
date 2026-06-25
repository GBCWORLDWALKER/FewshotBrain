from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtAdapter3D(nn.Module):
    def __init__(self, in_channels: int = 256, out_channels: int = 256) -> None:
        super().__init__()
        self.dwconv = nn.Conv3d(
            in_channels,
            in_channels,
            kernel_size=(3, 7, 7),
            padding=(1, 3, 3),
            groups=in_channels,
        )
        self.norm = nn.LayerNorm(in_channels, eps=1e-6)
        self.pwconv1 = nn.Linear(in_channels, 4 * in_channels)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        if x.shape[1] == shortcut.shape[1]:
            x = x + shortcut
        return x


class IdentityAdapter3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.out_channels = int(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class LinearAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        batch, query_tokens, channels = q.shape
        _, key_tokens, _ = k.shape

        q = self.q_proj(q).reshape(batch, query_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).reshape(batch, key_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).reshape(batch, key_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.matmul(k.transpose(-2, -1), v)
        k_sum = k.sum(dim=-2, keepdim=True).transpose(-2, -1)
        z = 1.0 / (torch.matmul(q, k_sum) + 1e-5)
        x = torch.matmul(q, kv) * z
        x = x.transpose(1, 2).reshape(batch, query_tokens, channels)
        return self.out_proj(x)


class LinearTransformerLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = LinearAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = LinearAttention(dim, num_heads=num_heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = q + self.self_attn(self.norm1(q), self.norm1(q), self.norm1(q))
        q = q + self.cross_attn(self.norm2(q), self.norm2(k), self.norm2(v))
        q = q + self.mlp(self.norm3(q))
        return q


class ConvMaskEncoder3D(nn.Sequential):
    """Legacy scalar-label mask encoder used by best_oneshot_superres.pth."""

    def __init__(self, out_dim: int) -> None:
        super().__init__(
            nn.Conv3d(1, out_dim // 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_dim // 4),
            nn.GELU(),
            nn.Conv3d(out_dim // 4, out_dim // 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_dim // 2),
            nn.GELU(),
            nn.Conv3d(out_dim // 2, out_dim, kernel_size=3, padding=1),
        )

    def forward(self, labels: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
        if labels.shape[-3:] != target_shape:
            labels = F.interpolate(labels.unsqueeze(1).float(), size=target_shape, mode="nearest")
        else:
            labels = labels.unsqueeze(1).float()
        return super().forward(labels)


class LabelEmbeddingMaskEncoder3D(nn.Module):
    """Encode label ids as categorical embeddings instead of scalar intensities."""

    def __init__(self, out_dim: int, num_embeddings: int) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding = nn.Embedding(self.num_embeddings, out_dim)
        self.smooth = nn.Sequential(
            nn.Conv3d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
            nn.InstanceNorm3d(out_dim),
            nn.GELU(),
            nn.Conv3d(out_dim, out_dim, kernel_size=1),
        )

    def forward(self, labels: torch.Tensor, target_shape: tuple[int, int, int]) -> torch.Tensor:
        if labels.shape[-3:] != target_shape:
            labels = F.interpolate(labels.unsqueeze(1).float(), size=target_shape, mode="nearest").squeeze(1)
        labels = labels.long().clamp(min=0, max=self.num_embeddings - 1)
        x = self.embedding(labels).permute(0, 4, 1, 2, 3).contiguous()
        return self.smooth(x)


class TransformerMatchingDecoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        mask_embed_dim: int = 16,
        mask_encoder_type: str = "scalar",
        max_mask_labels: int = 2048,
        position_encoding: str = "learned",
        coord_embed_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.position_encoding = str(position_encoding)
        self.coord_embed_scale = float(coord_embed_scale)
        self.pos_embed = nn.Parameter(torch.randn(1, dim, 16, 36, 36) * 0.02)
        self.coord_encoder = None
        if self.position_encoding in {"bbox_coord", "learned_plus_bbox"}:
            self.coord_encoder = nn.Sequential(
                nn.Conv3d(3, dim, kernel_size=1),
                nn.GELU(),
                nn.Conv3d(dim, dim, kernel_size=1),
            )
        elif self.position_encoding != "learned":
            raise ValueError(
                f"Unknown position_encoding={self.position_encoding!r}; "
                "expected learned, bbox_coord, or learned_plus_bbox."
            )
        if mask_encoder_type == "scalar":
            self.mask_encoder = ConvMaskEncoder3D(out_dim=dim)
        elif mask_encoder_type == "embedding":
            self.mask_encoder = LabelEmbeddingMaskEncoder3D(out_dim=dim, num_embeddings=max_mask_labels)
        else:
            raise ValueError(f"Unknown mask_encoder_type={mask_encoder_type!r}; expected scalar or embedding.")
        self.layers = nn.ModuleList(
            [LinearTransformerLayer(dim=dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )

    def pos_encoder(self, depth: int, height: int, width: int) -> torch.Tensor:
        if self.pos_embed.shape[2:] == (depth, height, width):
            return self.pos_embed
        return F.interpolate(self.pos_embed, size=(depth, height, width), mode="trilinear", align_corners=False)

    def spatial_encoder(
        self,
        depth: int,
        height: int,
        width: int,
        coord: torch.Tensor | None = None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        learned = self.pos_encoder(depth, height, width).to(device=device, dtype=dtype)
        if self.coord_encoder is None:
            return learned
        if coord is None:
            if self.position_encoding == "bbox_coord":
                return torch.zeros_like(learned)
            return learned
        if coord.shape[2:] != (depth, height, width):
            coord = F.interpolate(coord.float(), size=(depth, height, width), mode="trilinear", align_corners=False)
        coord_embed = self.coord_encoder(coord.to(device=device, dtype=dtype)) * self.coord_embed_scale
        if self.position_encoding == "bbox_coord":
            return coord_embed
        return learned + coord_embed

    def forward(
        self,
        q_feat: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        q_coord: torch.Tensor | None = None,
        s_coord: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, _, depth, height, width = q_feat.shape
        q_pos = self.spatial_encoder(depth, height, width, q_coord, device=q_feat.device, dtype=q_feat.dtype)
        s_pos = self.spatial_encoder(depth, height, width, s_coord, device=q_feat.device, dtype=q_feat.dtype)
        mask_features = self.mask_encoder(s_mask.long(), target_shape=(depth, height, width))

        memory = s_feat + mask_features + s_pos
        target = q_feat + q_pos
        memory_flat = memory.flatten(2).transpose(1, 2)
        target_flat = target.flatten(2).transpose(1, 2)

        x = target_flat
        for layer in self.layers:
            x = layer(x, memory_flat, memory_flat)
        return x.transpose(1, 2).reshape_as(q_feat)


class SuperResRefinementModule(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_filters: int = 16) -> None:
        super().__init__()
        mid_filters = base_filters * 2
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False),
            nn.Conv3d(in_channels, mid_filters, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(mid_filters),
            nn.ReLU(inplace=True),
        )
        self.up2_pre = nn.Upsample(scale_factor=(1, 2, 2), mode="trilinear", align_corners=False)
        self.up2_post = nn.Sequential(
            nn.Conv3d(mid_filters + 1, base_filters, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(base_filters),
            nn.ReLU(inplace=True),
        )
        self.res_block = nn.Sequential(
            nn.Conv3d(base_filters, base_filters, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_filters),
            nn.GELU(),
            nn.Conv3d(base_filters, base_filters, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_filters),
            nn.GELU(),
        )
        self.head = nn.Conv3d(base_filters, num_classes, kernel_size=1)

    def forward(self, feat: torch.Tensor, q_img: torch.Tensor) -> torch.Tensor:
        x = self.up1(feat)
        x = self.up2_pre(x)
        x = torch.cat([x, q_img], dim=1)
        x = self.up2_post(x)
        x = x + self.res_block(x)
        return self.head(x)


class MultiAtlasOneShotSegmentor3D(nn.Module):
    def __init__(
        self,
        atlas_config: dict[str, int],
        feature_dim: int = 256,
        adapter_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        mask_embed_dim: int = 16,
        mask_encoder_type: str = "scalar",
        max_mask_labels: int | None = None,
        refiner_base_filters: int = 16,
        position_encoding: str = "learned",
        coord_embed_scale: float = 1.0,
        use_adapter: bool = True,
    ) -> None:
        super().__init__()
        self.atlas_config = atlas_config
        self.feature_dim = int(feature_dim)
        self.adapter_dim = int(adapter_dim)
        self.use_adapter = bool(use_adapter)
        max_num_labels = max(atlas_config.values()) if atlas_config else 1
        if self.use_adapter:
            self.adapter = ConvNeXtAdapter3D(in_channels=feature_dim, out_channels=adapter_dim)
        else:
            if feature_dim != adapter_dim:
                raise ValueError("use_adapter=False requires feature_dim == adapter_dim.")
            self.adapter = IdentityAdapter3D(channels=adapter_dim)
        self.matcher = TransformerMatchingDecoder(
            dim=adapter_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            mask_embed_dim=mask_embed_dim,
            mask_encoder_type=mask_encoder_type,
            max_mask_labels=max(max_num_labels, int(max_mask_labels or 0), 1),
            position_encoding=position_encoding,
            coord_embed_scale=coord_embed_scale,
        )
        self.refiners = nn.ModuleDict(
            {
                name.replace(".", "_"): SuperResRefinementModule(
                    in_channels=adapter_dim,
                    num_classes=num_classes,
                    base_filters=refiner_base_filters,
                )
                for name, num_classes in atlas_config.items()
            }
        )

    def encode_query(self, q_feat: torch.Tensor) -> torch.Tensor:
        return self.adapter(q_feat)

    def encode_support(
        self,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        s_coord: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_emb = self.adapter(s_feat)
        _, _, depth, height, width = s_emb.shape
        pos = self.matcher.spatial_encoder(depth, height, width, s_coord, device=s_emb.device, dtype=s_emb.dtype)
        mask_features = self.matcher.mask_encoder(s_mask.long(), target_shape=(depth, height, width))
        support_memory = s_emb + mask_features + pos
        return s_emb, support_memory

    def decode_with_support_memory(
        self,
        q_emb: torch.Tensor,
        support_memory: torch.Tensor,
        q_coord: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, _, depth, height, width = q_emb.shape
        pos = self.matcher.spatial_encoder(depth, height, width, q_coord, device=q_emb.device, dtype=q_emb.dtype)
        target = q_emb + pos
        memory_flat = support_memory.flatten(2).transpose(1, 2)
        target_flat = target.flatten(2).transpose(1, 2)
        x = target_flat
        for layer in self.matcher.layers:
            x = layer(x, memory_flat, memory_flat)
        return x.transpose(1, 2).reshape_as(q_emb)

    def match(
        self,
        q_feat: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        q_coord: torch.Tensor | None = None,
        s_coord: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_emb = self.encode_query(q_feat)
        _, support_memory = self.encode_support(s_feat, s_mask, s_coord=s_coord)
        return self.decode_with_support_memory(q_emb, support_memory, q_coord=q_coord)

    def refine(self, decoded_feat: torch.Tensor, q_img: torch.Tensor, atlas_name: str) -> torch.Tensor:
        return self.refiners[atlas_name.replace(".", "_")](decoded_feat, q_img)

    def forward(
        self,
        q_feat: torch.Tensor,
        q_img: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        atlas_name: str,
        return_decoded: bool = False,
        q_coord: torch.Tensor | None = None,
        s_coord: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        decoded_feat = self.match(q_feat, s_feat, s_mask, q_coord=q_coord, s_coord=s_coord)
        logits = self.refine(decoded_feat, q_img, atlas_name)
        if return_decoded:
            return logits, decoded_feat
        return logits
