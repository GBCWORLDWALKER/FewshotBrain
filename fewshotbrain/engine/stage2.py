from __future__ import annotations

import datetime
import json
import os
import random
import time

import numpy as np
import SimpleITK as sitk
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.nn.functional as F
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from fewshotbrain.data.oneshot import OneShotFeatureDataset, ValidationDataset, scan_and_build_lut
from fewshotbrain.engine.losses import (
    DiceFocalLoss,
    compute_macro_dice_from_labels,
    outside_brain_foreground_penalty,
)
from fewshotbrain.models.segmentor import MultiAtlasOneShotSegmentor3D
from fewshotbrain.utils.io import ensure_dir


def _gaussian_window(patch_size: tuple[int, int, int], sigma_scale: float = 8.0) -> torch.Tensor:
    center_coords = [size // 2 for size in patch_size]
    sigmas = [max(1.0, size / sigma_scale) for size in patch_size]
    window = 1.0
    for axis, size in enumerate(patch_size):
        coords = torch.arange(size, dtype=torch.float32)
        gauss = torch.exp(-((coords - center_coords[axis]) ** 2) / (2.0 * sigmas[axis] ** 2))
        shape = [1, 1, 1]
        shape[axis] = size
        window = window * gauss.view(*shape)
    return (window / window.max()).float()


def _sliding_positions(size: int, patch: int, stride: int) -> list[int]:
    coords = list(range(0, max(1, size - patch + 1), stride))
    if not coords:
        return [0]
    if coords[-1] != size - patch:
        coords.append(size - patch)
    return coords


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _is_main_process() -> bool:
    return (not _is_distributed()) or dist.get_rank() == 0


def _setup_distributed(timeout_sec: int) -> tuple[torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(seconds=timeout_sec),
        )
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device_str = os.environ.get("TRAIN_DEVICE", "cuda")
        device = torch.device(device_str)

    return device, rank, world_size, local_rank


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _outside_fg_ratio(pred: torch.Tensor, brain_mask: torch.Tensor) -> float:
    pred_fg = pred > 0
    pred_fg_total = int(pred_fg.sum().item())
    if pred_fg_total == 0:
        return 0.0
    outside_fg = int((pred_fg & (brain_mask == 0)).sum().item())
    return float(outside_fg / pred_fg_total)


def dense_label_transfer_loss(
    decoded_feat: torch.Tensor,
    support_emb: torch.Tensor,
    query_mask: torch.Tensor,
    support_mask: torch.Tensor,
    temperature: float = 0.12,
    max_tokens_per_class: int = 64,
) -> torch.Tensor:
    """Low-res query tokens should classify against same-episode support label prototypes."""
    _, channels, depth, height, width = decoded_feat.shape
    q_low = F.interpolate(query_mask.unsqueeze(1).float(), size=(depth, height, width), mode="nearest").squeeze(1).long()
    s_low = F.interpolate(support_mask.unsqueeze(1).float(), size=(depth, height, width), mode="nearest").squeeze(1).long()
    max_tokens_per_class = max(1, int(max_tokens_per_class))
    losses: list[torch.Tensor] = []

    for batch_idx in range(decoded_feat.shape[0]):
        q_labels = torch.unique(q_low[batch_idx])
        s_labels = {int(label) for label in torch.unique(s_low[batch_idx]).detach().cpu().tolist() if int(label) > 0}
        common_labels = [int(label) for label in q_labels.detach().cpu().tolist() if int(label) > 0 and int(label) in s_labels]
        if len(common_labels) < 2:
            continue

        support_flat = support_emb[batch_idx].reshape(channels, -1)
        decoded_flat = decoded_feat[batch_idx].permute(1, 2, 3, 0).reshape(-1, channels)
        q_label_flat = q_low[batch_idx].reshape(-1)
        s_label_flat = s_low[batch_idx].reshape(-1)

        prototypes = []
        query_tokens = []
        query_targets = []
        for class_idx, label in enumerate(common_labels):
            support_pos = s_label_flat == label
            query_pos = torch.nonzero(q_label_flat == label, as_tuple=False).flatten()
            if not bool(support_pos.any()) or query_pos.numel() == 0:
                continue
            proto = support_flat[:, support_pos].mean(dim=1)
            if query_pos.numel() > max_tokens_per_class:
                perm = torch.randperm(query_pos.numel(), device=query_pos.device)[:max_tokens_per_class]
                query_pos = query_pos[perm]
            prototypes.append(proto)
            query_tokens.append(decoded_flat[query_pos])
            query_targets.append(torch.full((query_pos.numel(),), class_idx, device=decoded_feat.device, dtype=torch.long))

        if len(prototypes) < 2 or not query_tokens:
            continue
        proto_tensor = F.normalize(torch.stack(prototypes, dim=0), dim=1)
        token_tensor = F.normalize(torch.cat(query_tokens, dim=0), dim=1)
        target_tensor = torch.cat(query_targets, dim=0)
        logits = token_tensor @ proto_tensor.t() / max(1e-4, float(temperature))
        losses.append(F.cross_entropy(logits, target_tensor))

    if not losses:
        return torch.zeros((), device=decoded_feat.device, dtype=decoded_feat.dtype)
    return torch.stack(losses).mean()


class _ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyRegistrationFlowNet3D(nn.Module):
    """Small patch-level support-to-query flow predictor for Stage2 experiments."""

    def __init__(self, base_channels: int = 12) -> None:
        super().__init__()
        base = int(base_channels)
        self.enc1 = _ConvNormAct3D(2, base)
        self.enc2 = _ConvNormAct3D(base, base * 2, stride=2)
        self.enc3 = _ConvNormAct3D(base * 2, base * 4, stride=2)
        self.dec2 = _ConvNormAct3D(base * 6, base * 2)
        self.dec1 = _ConvNormAct3D(base * 3, base)
        self.out = nn.Conv3d(base, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, fixed_moving: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(fixed_moving)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        d2 = F.interpolate(e3, size=e2.shape[-3:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


def _flow_smoothness_loss(flow: torch.Tensor) -> torch.Tensor:
    dz = (flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]).abs().mean()
    dy = (flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]).abs().mean()
    dx = (flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]).abs().mean()
    return (dx + dy + dz) / 3.0


def _sitk_image_from_array(
    array: np.ndarray,
    *,
    full_shape: tuple[int, int, int] | None,
    pixel_id: int | None = None,
) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    if pixel_id is not None:
        image = sitk.Cast(image, pixel_id)
    if full_shape is not None:
        depth, height, width = (int(v) for v in full_shape)
        low_depth, low_height, low_width = (int(v) for v in array.shape)

        def spacing(full: int, low: int) -> float:
            return float(max(1, full - 1)) / float(max(1, low - 1))

        image.SetSpacing((spacing(width, low_width), spacing(height, low_height), spacing(depth, low_depth)))
    else:
        image.SetSpacing((1.0, 1.0, 1.0))
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return image


def _resize_patch_np(volume: np.ndarray, size: tuple[int, int, int]) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(volume, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(tensor, size=size, mode="trilinear", align_corners=False)
    return out.squeeze(0).squeeze(0).numpy().astype(np.float32, copy=False)


def _run_patch_demons_teacher(
    fixed: np.ndarray,
    moving: np.ndarray,
    *,
    registration_size: tuple[int, int, int],
    iterations: int,
    smoothing: float,
    histogram_match: bool,
) -> np.ndarray:
    full_shape = tuple(int(v) for v in fixed.shape)
    fixed_low = _resize_patch_np(fixed, registration_size)
    moving_low = _resize_patch_np(moving, registration_size)
    fixed_img = _sitk_image_from_array(fixed_low, full_shape=full_shape, pixel_id=sitk.sitkFloat32)
    moving_img = _sitk_image_from_array(moving_low, full_shape=full_shape, pixel_id=sitk.sitkFloat32)
    if histogram_match:
        matcher = sitk.HistogramMatchingImageFilter()
        matcher.SetNumberOfHistogramLevels(64)
        matcher.SetNumberOfMatchPoints(12)
        matcher.ThresholdAtMeanIntensityOn()
        moving_img = matcher.Execute(moving_img, fixed_img)
    demons = sitk.FastSymmetricForcesDemonsRegistrationFilter()
    demons.SetNumberOfIterations(int(iterations))
    demons.SetStandardDeviations(float(smoothing))
    displacement = demons.Execute(fixed_img, moving_img)
    return sitk.GetArrayFromImage(displacement).astype(np.float32, copy=False)


def _build_patch_teacher_flow(
    q_img_cpu: torch.Tensor,
    s_img_cpu: torch.Tensor,
    *,
    registration_size: tuple[int, int, int],
    iterations: int,
    smoothing: float,
    histogram_match: bool,
    device: torch.device,
) -> torch.Tensor:
    flows = []
    q_np = q_img_cpu.detach().cpu().numpy()
    s_np = s_img_cpu.detach().cpu().numpy()
    for batch_idx in range(q_np.shape[0]):
        flow = _run_patch_demons_teacher(
            q_np[batch_idx, 0].astype(np.float32, copy=False),
            s_np[batch_idx, 0].astype(np.float32, copy=False),
            registration_size=registration_size,
            iterations=iterations,
            smoothing=smoothing,
            histogram_match=histogram_match,
        )
        flows.append(torch.from_numpy(flow).permute(3, 0, 1, 2))
    return torch.stack(flows, dim=0).float().to(device, non_blocking=device.type == "cuda")


def _downsample_image_for_flow(image: torch.Tensor, feature_shape: tuple[int, int, int]) -> torch.Tensor:
    return F.interpolate(image.float(), size=feature_shape, mode="trilinear", align_corners=False)


def _feature_warp_grid_from_physical_flow(
    flow: torch.Tensor,
    *,
    image_shape: tuple[int, int, int],
    feature_shape: tuple[int, int, int],
) -> torch.Tensor:
    batch = flow.shape[0]
    depth, height, width = (int(v) for v in feature_shape)
    img_depth, img_height, img_width = (int(v) for v in image_shape)
    device, dtype = flow.device, flow.dtype
    z_phys = torch.linspace(0.0, float(max(0, img_depth - 1)), depth, device=device, dtype=dtype)
    y_phys = torch.linspace(0.0, float(max(0, img_height - 1)), height, device=device, dtype=dtype)
    x_phys = torch.linspace(0.0, float(max(0, img_width - 1)), width, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(z_phys, y_phys, x_phys, indexing="ij")
    x_spacing = float(max(1, img_width - 1)) / float(max(1, width - 1))
    y_spacing = float(max(1, img_height - 1)) / float(max(1, height - 1))
    z_spacing = float(max(1, img_depth - 1)) / float(max(1, depth - 1))
    x_idx = (xx.unsqueeze(0) + flow[:, 0]) / x_spacing
    y_idx = (yy.unsqueeze(0) + flow[:, 1]) / y_spacing
    z_idx = (zz.unsqueeze(0) + flow[:, 2]) / z_spacing
    grid = torch.stack(
        [
            (2.0 * x_idx / float(max(1, width - 1))) - 1.0,
            (2.0 * y_idx / float(max(1, height - 1))) - 1.0,
            (2.0 * z_idx / float(max(1, depth - 1))) - 1.0,
        ],
        dim=-1,
    )
    return grid.reshape(batch, depth, height, width, 3)


def _image_warp_grid_from_physical_flow(flow: torch.Tensor, image_shape: tuple[int, int, int]) -> torch.Tensor:
    batch = flow.shape[0]
    depth, height, width = (int(v) for v in image_shape)
    device, dtype = flow.device, flow.dtype
    flow_img = F.interpolate(flow, size=image_shape, mode="trilinear", align_corners=True)
    z_axis = torch.arange(depth, device=device, dtype=dtype)
    y_axis = torch.arange(height, device=device, dtype=dtype)
    x_axis = torch.arange(width, device=device, dtype=dtype)
    zz, yy, xx = torch.meshgrid(z_axis, y_axis, x_axis, indexing="ij")
    x_idx = xx.unsqueeze(0) + flow_img[:, 0]
    y_idx = yy.unsqueeze(0) + flow_img[:, 1]
    z_idx = zz.unsqueeze(0) + flow_img[:, 2]
    grid = torch.stack(
        [
            (2.0 * x_idx / float(max(1, width - 1))) - 1.0,
            (2.0 * y_idx / float(max(1, height - 1))) - 1.0,
            (2.0 * z_idx / float(max(1, depth - 1))) - 1.0,
        ],
        dim=-1,
    )
    return grid.reshape(batch, depth, height, width, 3)


def _warp_support_episode(
    s_feat: torch.Tensor,
    s_mask: torch.Tensor,
    flow: torch.Tensor,
    *,
    image_shape: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_shape = tuple(int(v) for v in s_feat.shape[-3:])
    feat_grid = _feature_warp_grid_from_physical_flow(flow, image_shape=image_shape, feature_shape=feature_shape)
    warped_feat = F.grid_sample(s_feat.float(), feat_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    mask_grid = _image_warp_grid_from_physical_flow(flow, image_shape)
    warped_mask = F.grid_sample(
        s_mask.unsqueeze(1).float(),
        mask_grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(1).long()
    return warped_feat, warped_mask


def sliding_window_validate(
    model: torch.nn.Module,
    q_feat_np,
    q_img: torch.Tensor,
    s_feat_np,
    s_mask: torch.Tensor,
    atlas_name: str,
    num_classes: int,
    q_coord_np=None,
    s_coord_np=None,
    patch_size_feat: tuple[int, int, int] = (32, 32, 32),
    scale_factor: int = 4,
    overlap: float = 0.5,
    sw_batch_size: int = 4,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    model.eval()
    device = torch.device(device)

    depth, feat_h, feat_w, _ = q_feat_np.shape
    _, img_d, img_h, img_w = q_img.shape
    patch_d, patch_h, patch_w = patch_size_feat
    patch_img = (patch_d, patch_h * scale_factor, patch_w * scale_factor)
    stride = tuple(max(1, int(size * (1 - overlap))) for size in patch_size_feat)

    z_positions = _sliding_positions(depth, patch_d, stride[0])
    y_positions = _sliding_positions(feat_h, patch_h, stride[1])
    x_positions = _sliding_positions(feat_w, patch_w, stride[2])
    coords = [(z, y, x) for z in z_positions for y in y_positions for x in x_positions]

    gaussian = _gaussian_window(patch_img).to(device)
    logits_acc = torch.zeros((num_classes, img_d, img_h, img_w), dtype=torch.float32)
    count_map = torch.zeros((1, img_d, img_h, img_w), dtype=torch.float32)

    with torch.inference_mode():
        for batch_start in range(0, len(coords), sw_batch_size):
            batch_coords = coords[batch_start : batch_start + sw_batch_size]
            q_feat_batch = []
            q_img_batch = []
            s_feat_batch = []
            s_mask_batch = []
            q_coord_batch = []
            s_coord_batch = []

            for z, y, x in batch_coords:
                q_feat_crop = q_feat_np[z : z + patch_d, y : y + patch_h, x : x + patch_w, :]
                s_feat_crop = s_feat_np[z : z + patch_d, y : y + patch_h, x : x + patch_w, :]
                z_img, y_img, x_img = z, y * scale_factor, x * scale_factor
                q_img_crop = q_img[:, z_img : z_img + patch_img[0], y_img : y_img + patch_img[1], x_img : x_img + patch_img[2]]
                s_mask_crop = s_mask[z_img : z_img + patch_img[0], y_img : y_img + patch_img[1], x_img : x_img + patch_img[2]]

                q_feat_batch.append(torch.from_numpy(q_feat_crop.copy()).permute(3, 0, 1, 2).float())
                s_feat_batch.append(torch.from_numpy(s_feat_crop.copy()).permute(3, 0, 1, 2).float())
                q_img_batch.append(q_img_crop.float())
                s_mask_batch.append(s_mask_crop.long())
                if q_coord_np is not None and s_coord_np is not None:
                    q_coord_batch.append(torch.from_numpy(q_coord_np[:, z : z + patch_d, y : y + patch_h, x : x + patch_w].copy()).float())
                    s_coord_batch.append(torch.from_numpy(s_coord_np[:, z : z + patch_d, y : y + patch_h, x : x + patch_w].copy()).float())

            model_kwargs = {}
            if q_coord_batch and s_coord_batch:
                model_kwargs["q_coord"] = torch.stack(q_coord_batch).to(device, non_blocking=True)
                model_kwargs["s_coord"] = torch.stack(s_coord_batch).to(device, non_blocking=True)
            logits = model(
                torch.stack(q_feat_batch).to(device, non_blocking=True),
                torch.stack(q_img_batch).to(device, non_blocking=True),
                torch.stack(s_feat_batch).to(device, non_blocking=True),
                torch.stack(s_mask_batch).to(device, non_blocking=True),
                atlas_name=atlas_name,
                **model_kwargs,
            )
            probs = (torch.softmax(logits, dim=1) * gaussian.unsqueeze(0).unsqueeze(0)).cpu()

            for local_idx, (z, y, x) in enumerate(batch_coords):
                z_img, y_img, x_img = z, y * scale_factor, x * scale_factor
                logits_acc[:, z_img : z_img + patch_img[0], y_img : y_img + patch_img[1], x_img : x_img + patch_img[2]] += probs[local_idx]
                count_map[:, z_img : z_img + patch_img[0], y_img : y_img + patch_img[1], x_img : x_img + patch_img[2]] += gaussian.cpu().unsqueeze(0)

    logits_acc /= count_map.clamp_min(1e-6)
    return torch.argmax(logits_acc, dim=0).short()


def build_stage2_components(config: dict, rank: int = 0, world_size: int = 1) -> tuple[dict[str, DataLoader], dict[str, ValidationDataset], dict[str, int], dict[str, DistributedSampler | None]]:
    train_loaders: dict[str, DataLoader] = {}
    val_datasets: dict[str, ValidationDataset] = {}
    atlas_config: dict[str, int] = {}
    train_samplers: dict[str, DistributedSampler | None] = {}

    atlas_names = config["data"]["atlas_names"]
    save_dir = ensure_dir(config["paths"]["save_dir"])
    lut_cache_dir = ensure_dir(save_dir / "lut_cache")
    for atlas_name in atlas_names:
        per_dataset_scan = config["data"].get("label_scan_subjects_per_dataset")
        scan_tag = f"perds{per_dataset_scan}" if per_dataset_scan else f"scan{config['data']['label_scan_subjects']}"
        cache_key = f"{atlas_name.replace('/', '_')}_{scan_tag}.json"
        lut_cache = lut_cache_dir / cache_key
        if world_size <= 1 or rank == 0:
            if lut_cache.exists():
                print(f"[stage2] loading LUT cache for {atlas_name}: {lut_cache}", flush=True)
                with open(lut_cache, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                mapping = {int(k): int(v) for k, v in payload["mapping"].items()}
                n_classes = int(payload["n_classes"])
            else:
                print(f"[stage2] building LUT cache for {atlas_name}: {lut_cache}", flush=True)
                mapping, n_classes = scan_and_build_lut(
                    config["paths"]["data_dir"],
                    atlas_name,
                    num_scan=config["data"]["label_scan_subjects"],
                    per_dataset_scan=per_dataset_scan,
                )
                with open(lut_cache, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "atlas_name": atlas_name,
                            "label_scan_subjects": int(config["data"]["label_scan_subjects"]),
                            "mapping": {str(k): int(v) for k, v in mapping.items()},
                            "n_classes": int(n_classes),
                        },
                        f,
                        indent=2,
                        sort_keys=True,
                    )
                print(f"[stage2] wrote LUT cache for {atlas_name}: n_classes={n_classes}", flush=True)
        else:
            while not lut_cache.exists():
                time.sleep(1)
            with open(lut_cache, "r", encoding="utf-8") as f:
                payload = json.load(f)
            mapping = {int(k): int(v) for k, v in payload["mapping"].items()}
            n_classes = int(payload["n_classes"])
        if _is_distributed():
            dist.barrier()
        atlas_config[atlas_name] = n_classes

        full_ds = OneShotFeatureDataset(
            feature_dir=config["paths"]["feature_dir"],
            atlas_dir=config["paths"]["data_dir"],
            atlas_name=atlas_name,
            image_name=config["data"]["image_name"],
            label_mapping=mapping,
            crop_size_feat=tuple(config["data"]["crop_size_feat"]),
            img_size=config["data"]["img_size"],
            cache_masks=config["data"]["cache_masks"],
            cache_images=bool(config["data"].get("cache_images", False)),
            synthetic_label_tasks=bool(config["data"].get("synthetic_label_tasks", False)),
            synthetic_task_prob=float(config["data"].get("synthetic_task_prob", 1.0)),
            synthetic_min_groups=int(config["data"].get("synthetic_min_groups", 2)),
            synthetic_max_groups=int(config["data"].get("synthetic_max_groups", 16)),
            label_balanced_crop_prob=float(config["data"].get("label_balanced_crop_prob", 0.0)),
            label_cache_max_voxels=int(config["data"].get("label_cache_max_voxels", 4096)),
        )

        indices = list(range(len(full_ds)))
        random.Random(config["seed"]).shuffle(indices)
        split = int(len(indices) * (1 - config["data"]["val_ratio"]))
        train_indices = indices[:split]
        val_indices = indices[split:] or indices[-1:]

        train_subset = Subset(full_ds, train_indices)
        sampler = None
        if world_size > 1:
            sampler = DistributedSampler(train_subset, num_replicas=world_size, rank=rank, shuffle=True)

        train_loaders[atlas_name] = DataLoader(
            train_subset,
            batch_size=config["training"]["batch_size"],
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=config["training"]["num_workers"],
            pin_memory=True,
            drop_last=True,
        )
        val_datasets[atlas_name] = ValidationDataset(full_ds, val_indices)
        train_samplers[atlas_name] = sampler

    return train_loaders, val_datasets, atlas_config, train_samplers


def build_stage2_model(config: dict, atlas_config: dict[str, int]) -> MultiAtlasOneShotSegmentor3D:
    model_cfg = config["model"]
    return MultiAtlasOneShotSegmentor3D(
        atlas_config=atlas_config,
        feature_dim=model_cfg["feature_dim"],
        adapter_dim=model_cfg["adapter_dim"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        mask_embed_dim=model_cfg.get("mask_embed_dim", 16),
        mask_encoder_type=model_cfg.get("mask_encoder_type", "scalar"),
        max_mask_labels=model_cfg.get("max_mask_labels"),
        position_encoding=model_cfg.get("position_encoding", "learned"),
        coord_embed_scale=model_cfg.get("coord_embed_scale", 1.0),
        use_adapter=bool(model_cfg.get("use_adapter", True)),
    )


def train_stage2(config: dict) -> None:
    os.environ.setdefault("TRAIN_DEVICE", config["training"]["device"])
    timeout_sec = int(config["training"].get("dist_timeout_sec", 1800))
    device, rank, world_size, local_rank = _setup_distributed(timeout_sec)
    save_dir = ensure_dir(config["paths"]["save_dir"])
    train_loaders, val_datasets, atlas_config, train_samplers = build_stage2_components(config, rank=rank, world_size=world_size)
    model = build_stage2_model(config, atlas_config).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    lowres_aux_weight = float(config["training"].get("lowres_label_transfer_aux_weight", 0.0))
    lowres_aux_heads = None
    if lowres_aux_weight > 0:
        if world_size > 1:
            raise ValueError("lowres_label_transfer_aux_weight currently supports single-process training only.")
        adapter_dim = int(config["model"]["adapter_dim"])
        lowres_aux_heads = nn.ModuleDict(
            {
                name.replace(".", "_"): nn.Conv3d(adapter_dim, num_classes, kernel_size=1)
                for name, num_classes in atlas_config.items()
            }
        ).to(device)
    reg_cfg = config["training"].get("registration", {})
    reg_enabled = bool(reg_cfg.get("enabled", False))
    if reg_enabled and world_size > 1:
        raise ValueError("Stage2 registration experiment currently supports single-process training only.")
    registration_flow_net = None
    if reg_enabled:
        registration_flow_net = TinyRegistrationFlowNet3D(
            base_channels=int(reg_cfg.get("base_channels", 12)),
        ).to(device)
    reg_warp_prob = float(reg_cfg.get("warp_prob", 0.5 if reg_enabled else 0.0))
    reg_teacher_weight = float(reg_cfg.get("teacher_weight", 0.1 if reg_enabled else 0.0))
    reg_smoothness_weight = float(reg_cfg.get("smoothness_weight", 0.02))
    reg_smooth_l1_beta = float(reg_cfg.get("smooth_l1_beta", 1.0))
    reg_iterations = int(reg_cfg.get("demons_iterations", 5))
    reg_smoothing = float(reg_cfg.get("demons_smoothing", 1.2))
    reg_histogram_match = bool(reg_cfg.get("histogram_match", True))
    reg_detach_warp_flow = bool(reg_cfg.get("detach_warp_flow", False))
    reg_warp_coord_to_query = bool(reg_cfg.get("warp_coord_to_query", True))
    trainable_parameters = list(model.parameters())
    if lowres_aux_heads is not None:
        trainable_parameters += list(lowres_aux_heads.parameters())
    if registration_flow_net is not None:
        trainable_parameters += list(registration_flow_net.parameters())
    optimizer = optim.AdamW(
        trainable_parameters,
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["training"]["epochs"])
    criterion = DiceFocalLoss(
        gamma=config["training"]["gamma"],
        bg_weight=config["training"]["bg_weight"],
        include_background=bool(config["training"].get("dice_include_background", False)),
        class_balanced_focal=bool(config["training"].get("class_balanced_focal", False)),
        focal_class_weight_power=float(config["training"].get("focal_class_weight_power", 0.5)),
        focal_class_weight_max=float(config["training"].get("focal_class_weight_max", 8.0)),
        dice_class_weight_power=float(config["training"].get("dice_class_weight_power", 0.0)),
        dice_class_weight_max=float(config["training"].get("dice_class_weight_max", 8.0)),
        boundary_weight=float(config["training"].get("boundary_weight", 0.0)),
        boundary_kernel_size=int(config["training"].get("boundary_kernel_size", 3)),
    )
    bg_penalty_weight = float(config["training"].get("query_bg_penalty_weight", 0.0))
    dense_corr_weight = float(config["training"].get("dense_correspondence_weight", 0.0))
    dense_corr_temperature = float(config["training"].get("dense_correspondence_temperature", 0.12))
    dense_corr_max_tokens = int(config["training"].get("dense_correspondence_max_tokens_per_class", 64))
    apply_val_brainmask = bool(config["training"].get("apply_val_brainmask", False))
    use_amp = bool(config["training"].get("amp", False)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    start_epoch = 0
    best_val = -1.0

    resume_path = config["paths"].get("resume_checkpoint")
    if not resume_path and config["training"].get("auto_resume", False):
        latest_checkpoint = save_dir / "latest_stage2.pth"
        if latest_checkpoint.exists():
            resume_path = str(latest_checkpoint)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model_state = checkpoint.get("model", checkpoint.get("model_state"))
        if model_state is None:
            raise KeyError(f"Stage2 checkpoint has no model state: {resume_path}")
        resume_strict = bool(config["training"].get("resume_strict", True))
        if resume_strict:
            _unwrap_model(model).load_state_dict(model_state, strict=True)
        else:
            target_state = _unwrap_model(model).state_dict()
            compatible_state = {}
            skipped_keys = []
            for key, value in model_state.items():
                clean_key = key.replace("module.", "")
                if clean_key in target_state and tuple(target_state[clean_key].shape) == tuple(value.shape):
                    compatible_state[clean_key] = value
                else:
                    skipped_keys.append(clean_key)
            missing, unexpected = _unwrap_model(model).load_state_dict(compatible_state, strict=False)
            if _is_main_process():
                print(
                    f"Loaded {len(compatible_state)} compatible Stage2 tensors from {resume_path}; "
                    f"skipped={len(skipped_keys)} missing={len(missing)} unexpected={len(unexpected)}",
                    flush=True,
                )
        if lowres_aux_heads is not None and "lowres_aux_heads" in checkpoint:
            lowres_aux_heads.load_state_dict(checkpoint["lowres_aux_heads"], strict=True)
        if registration_flow_net is not None and "registration_flow_net" in checkpoint:
            registration_flow_net.load_state_dict(checkpoint["registration_flow_net"], strict=True)
        if config["training"].get("resume_optimizer", True) and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if config["training"].get("resume_scheduler", True) and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if config["training"].get("resume_scaler", True) and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        best_val = float(checkpoint.get("best_dice", checkpoint.get("avg_dice", best_val)))
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        if config["training"].get("reset_epoch_on_resume", False):
            start_epoch = 0
        if config["training"].get("reset_best_on_resume", False):
            best_val = -1.0
        if _is_main_process():
            print(f"Resumed Stage2 from {resume_path} at epoch {start_epoch}; best_val={best_val:.4f}")

    def get_iterator(loader: DataLoader):
        while True:
            for batch in loader:
                yield batch

    train_iterators = {name: get_iterator(loader) for name, loader in train_loaders.items()}
    atlas_names = list(atlas_config.keys())
    val_mode = str(config["training"].get("val_mode", "sliding_window"))

    for epoch in range(start_epoch, config["training"]["epochs"]):
        for sampler in train_samplers.values():
            if sampler is not None:
                sampler.set_epoch(epoch)
        model.train()
        if lowres_aux_heads is not None:
            lowres_aux_heads.train()
        if registration_flow_net is not None:
            registration_flow_net.train()
        epoch_losses = {name: 0.0 for name in atlas_names}
        counts = {name: 0 for name in atlas_names}
        epoch_reg_loss = 0.0
        epoch_reg_count = 0
        epoch_warp_count = 0

        pbar = tqdm(
            range(config["training"]["steps_per_epoch"]),
            desc=f"Train {epoch + 1}",
            leave=False,
            disable=not _is_main_process(),
        )
        for step in pbar:
            atlas_name = random.Random(epoch * 100000 + step).choice(atlas_names)
            batch = next(train_iterators[atlas_name])

            q_img_cpu = batch["query_img"]
            s_img_cpu = batch.get("support_img")
            q_feat = batch["query_feat"].to(device)
            q_img = q_img_cpu.to(device)
            s_feat = batch["support_feat"].to(device)
            q_mask = batch["query_mask"].to(device).long()
            q_brain_mask = batch["query_brain_mask"].to(device).long()
            s_mask = batch["support_mask"].to(device).long()
            q_coord = batch.get("query_coord")
            s_coord = batch.get("support_coord")
            q_coord = q_coord.to(device) if q_coord is not None else None
            s_coord = s_coord.to(device) if s_coord is not None else None
            s_feat_model = s_feat
            s_mask_model = s_mask
            s_coord_model = s_coord
            registration_loss = torch.zeros((), device=device)
            registration_data_loss = torch.zeros((), device=device)
            registration_smooth_loss = torch.zeros((), device=device)
            warped_episode = False

            if registration_flow_net is not None:
                if s_img_cpu is None:
                    raise KeyError("registration.enabled requires support_img in Stage2 batches.")
                s_img = s_img_cpu.to(device)
                feature_shape = tuple(int(v) for v in s_feat.shape[-3:])
                teacher_flow = _build_patch_teacher_flow(
                    q_img_cpu,
                    s_img_cpu,
                    registration_size=tuple(int(v) for v in reg_cfg.get("registration_size", feature_shape)),
                    iterations=reg_iterations,
                    smoothing=reg_smoothing,
                    histogram_match=reg_histogram_match,
                    device=device,
                )
                flow_input = torch.cat(
                    [
                        _downsample_image_for_flow(q_img, feature_shape),
                        _downsample_image_for_flow(s_img, feature_shape),
                    ],
                    dim=1,
                )
                pred_flow = registration_flow_net(flow_input)
                if teacher_flow.shape[-3:] != pred_flow.shape[-3:]:
                    teacher_flow = F.interpolate(
                        teacher_flow.float(),
                        size=pred_flow.shape[-3:],
                        mode="trilinear",
                        align_corners=True,
                    )
                registration_data_loss = F.smooth_l1_loss(
                    pred_flow.float(),
                    teacher_flow.float(),
                    beta=reg_smooth_l1_beta,
                )
                registration_smooth_loss = _flow_smoothness_loss(pred_flow.float())
                registration_loss = registration_data_loss + reg_smoothness_weight * registration_smooth_loss
                if random.Random(epoch * 100000 + step + 777).random() < reg_warp_prob:
                    flow_for_warp = pred_flow.detach() if reg_detach_warp_flow else pred_flow
                    s_feat_model, s_mask_model = _warp_support_episode(
                        s_feat,
                        s_mask,
                        flow_for_warp.float(),
                        image_shape=tuple(int(v) for v in q_img.shape[-3:]),
                    )
                    s_coord_model = q_coord if reg_warp_coord_to_query else s_coord
                    warped_episode = True

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if dense_corr_weight > 0 or lowres_aux_heads is not None:
                    preds, decoded_feat = model(
                        q_feat,
                        q_img,
                        s_feat_model,
                        s_mask_model,
                        atlas_name=atlas_name,
                        return_decoded=True,
                        q_coord=q_coord,
                        s_coord=s_coord_model,
                    )
                else:
                    preds = model(
                        q_feat,
                        q_img,
                        s_feat_model,
                        s_mask_model,
                        atlas_name=atlas_name,
                        q_coord=q_coord,
                        s_coord=s_coord_model,
                    )
                    decoded_feat = None
            base_loss, focal_loss, dice_loss = criterion(preds.float(), q_mask)
            bg_penalty = outside_brain_foreground_penalty(preds.float(), q_brain_mask)
            corr_loss = torch.zeros((), device=device)
            if dense_corr_weight > 0 and decoded_feat is not None:
                support_emb = _unwrap_model(model).adapter(s_feat_model)
                corr_loss = dense_label_transfer_loss(
                    decoded_feat.float(),
                    support_emb.float(),
                    q_mask,
                    s_mask_model,
                    temperature=dense_corr_temperature,
                    max_tokens_per_class=dense_corr_max_tokens,
                )
            lowres_aux_loss = torch.zeros((), device=device)
            if lowres_aux_heads is not None and decoded_feat is not None:
                q_low = F.interpolate(
                    q_mask.unsqueeze(1).float(),
                    size=decoded_feat.shape[-3:],
                    mode="nearest",
                ).squeeze(1).long()
                aux_logits = lowres_aux_heads[atlas_name.replace(".", "_")](decoded_feat.float())
                lowres_aux_loss, _, _ = criterion(aux_logits.float(), q_low)
            loss = (
                base_loss
                + bg_penalty_weight * bg_penalty
                + dense_corr_weight * corr_loss
                + lowres_aux_weight * lowres_aux_loss
                + reg_teacher_weight * registration_loss
            )
            loss_is_finite = torch.isfinite(loss).to(device)
            if _is_distributed():
                dist.all_reduce(loss_is_finite, op=dist.ReduceOp.MIN)
            if not bool(loss_is_finite.item()):
                if _is_main_process():
                    print(f"[warn] skip non-finite loss at epoch={epoch + 1} step={step + 1} atlas={atlas_name}")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_parameters, config["training"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            epoch_losses[atlas_name] += loss.item()
            counts[atlas_name] += 1
            if registration_flow_net is not None:
                epoch_reg_loss += float(registration_loss.detach().cpu().item())
                epoch_reg_count += 1
                epoch_warp_count += int(warped_episode)
            if _is_main_process():
                pbar.set_postfix(
                    atlas=atlas_name,
                    loss=f"{loss.item():.3f}",
                    focal=f"{focal_loss.item():.3f}",
                    dice=f"{dice_loss.item():.3f}",
                    bgpen=f"{bg_penalty.item():.3f}",
                    corr=f"{corr_loss.item():.3f}",
                    aux=f"{lowres_aux_loss.item():.3f}",
                    reg=f"{registration_loss.item():.3f}",
                    warp=int(warped_episode),
                )

        scheduler.step()

        if (epoch + 1) % config["training"]["val_interval"] != 0:
            continue

        if _is_distributed():
            dist.barrier()

        if _is_main_process():
            eval_model = _unwrap_model(model)
            eval_model.eval()
            if lowres_aux_heads is not None:
                lowres_aux_heads.eval()
            val_scores = {}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with torch.no_grad():
                for atlas_name, val_ds in val_datasets.items():
                    atlas_dice = []
                    atlas_outside_fg = []
                    if val_mode == "quick_patch":
                        quick_val_patches = max(1, int(config["training"].get("quick_val_patches", 2)))
                        for patch_id in range(quick_val_patches):
                            val_local_idx = random.Random(epoch * 100000 + patch_id).randint(0, len(val_ds) - 1)
                            query_index = val_ds.indices[val_local_idx]
                            patch = val_ds.base_ds[query_index]
                            logits = eval_model(
                                patch["query_feat"].unsqueeze(0).to(device),
                                patch["query_img"].unsqueeze(0).to(device),
                                patch["support_feat"].unsqueeze(0).to(device),
                                patch["support_mask"].unsqueeze(0).to(device),
                                atlas_name=atlas_name,
                                q_coord=patch.get("query_coord").unsqueeze(0).to(device) if patch.get("query_coord") is not None else None,
                                s_coord=patch.get("support_coord").unsqueeze(0).to(device) if patch.get("support_coord") is not None else None,
                            )
                            pred = torch.argmax(logits[0], dim=0).cpu().short()
                            if apply_val_brainmask:
                                pred = pred.clone()
                                pred[patch["query_brain_mask"] == 0] = 0
                            dice = compute_macro_dice_from_labels(pred, patch["query_mask"], atlas_config[atlas_name])
                            atlas_dice.append(dice)
                            atlas_outside_fg.append(_outside_fg_ratio(pred, patch["query_brain_mask"]))
                    else:
                        max_val_samples = min(len(val_ds), config["training"].get("max_val_samples", len(val_ds)))
                        for i in range(max_val_samples):
                            sample = val_ds[i]
                            pred = sliding_window_validate(
                                model=eval_model,
                                q_feat_np=sample["query_feat"],
                                q_img=sample["query_img"],
                                s_feat_np=sample["support_feat"],
                                s_mask=sample["support_mask"],
                                atlas_name=atlas_name,
                                num_classes=atlas_config[atlas_name],
                                q_coord_np=sample.get("query_coord"),
                                s_coord_np=sample.get("support_coord"),
                                patch_size_feat=tuple(config["data"]["crop_size_feat"]),
                                sw_batch_size=config["training"].get("val_sw_batch_size", 2),
                                overlap=config["training"].get("val_overlap", 0.5),
                                device=device,
                            )
                            if apply_val_brainmask:
                                pred = pred.clone()
                                pred[sample["query_brain_mask"] == 0] = 0
                            dice = compute_macro_dice_from_labels(pred, sample["query_mask"], atlas_config[atlas_name])
                            atlas_dice.append(dice)
                            atlas_outside_fg.append(_outside_fg_ratio(pred, sample["query_brain_mask"]))
                    val_scores[atlas_name] = sum(atlas_dice) / len(atlas_dice)
                    val_outside_scores = sum(atlas_outside_fg) / len(atlas_outside_fg)
                    val_scores[f"{atlas_name}_outside_fg_ratio"] = val_outside_scores

            dice_scores = {k: v for k, v in val_scores.items() if not k.endswith("_outside_fg_ratio")}
            outside_scores = {k: v for k, v in val_scores.items() if k.endswith("_outside_fg_ratio")}
            avg_dice = sum(dice_scores.values()) / len(dice_scores)
            summary = " | ".join(f"{name}: {epoch_losses[name] / max(1, counts[name]):.4f}" for name in atlas_names)
            reg_summary = ""
            if registration_flow_net is not None:
                reg_summary = (
                    f" | reg={epoch_reg_loss / max(1, epoch_reg_count):.4f}"
                    f" warp_rate={epoch_warp_count / max(1, epoch_reg_count):.3f}"
                )
            val_summary = " | ".join(f"{name}: {score:.4f}" for name, score in dice_scores.items())
            outside_summary = " | ".join(f"{name.replace('_outside_fg_ratio', '')}: {score:.4f}" for name, score in outside_scores.items())
            print(f"Epoch {epoch + 1} train loss: {summary}{reg_summary}")
            print(f"Epoch {epoch + 1} val dice: {val_summary} | avg={avg_dice:.4f}")
            print(f"Epoch {epoch + 1} val outside_fg_ratio: {outside_summary}")

            current_best = max(best_val, avg_dice)
            checkpoint_payload = {
                "epoch": epoch,
                "model": _unwrap_model(model).state_dict(),
                "lowres_aux_heads": lowres_aux_heads.state_dict() if lowres_aux_heads is not None else None,
                "registration_flow_net": registration_flow_net.state_dict() if registration_flow_net is not None else None,
                "registration_config": dict(reg_cfg) if registration_flow_net is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "config": atlas_config,
                "model_config": dict(config["model"]),
                "avg_dice": avg_dice,
                "best_dice": current_best,
            }
            latest_path = save_dir / "latest_stage2.pth"
            torch.save(checkpoint_payload, latest_path)
            if config["training"].get("save_epoch_checkpoints", False):
                epoch_path = save_dir / f"epoch_{epoch + 1:03d}_stage2.pth"
                torch.save(checkpoint_payload, epoch_path)
                keep_last = int(config["training"].get("keep_last_epoch_checkpoints", 0) or 0)
                if keep_last > 0:
                    epoch_ckpts = sorted(save_dir.glob("epoch_*_stage2.pth"), key=lambda path: path.stat().st_mtime)
                    for old_path in epoch_ckpts[:-keep_last]:
                        old_path.unlink(missing_ok=True)
            if avg_dice > best_val:
                best_val = avg_dice
                torch.save(
                    {
                        "epoch": epoch,
                        "model": _unwrap_model(model).state_dict(),
                        "lowres_aux_heads": lowres_aux_heads.state_dict() if lowres_aux_heads is not None else None,
                        "registration_flow_net": registration_flow_net.state_dict() if registration_flow_net is not None else None,
                        "registration_config": dict(reg_cfg) if registration_flow_net is not None else None,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "config": atlas_config,
                        "model_config": dict(config["model"]),
                        "best_dice": best_val,
                    },
                    save_dir / "best_stage2.pth",
                )

        if _is_distributed():
            dist.barrier()

    if _is_distributed():
        dist.destroy_process_group()
