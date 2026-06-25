from __future__ import annotations

import math
import os

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import ConcatDataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from fewshotbrain.data.mri_slices import MRISelfSupervisedDataset
from fewshotbrain.models.dino import DinoConvNeXt
from fewshotbrain.models.stage1 import ConvNeXtUNet, FPNNeck, MultiTaskSlicePredictionModel, WeakDecoderTrunk
from fewshotbrain.utils.io import ensure_dir


def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    values = [math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2)) for x in range(window_size)]
    gauss = torch.tensor(values)
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    one_d = gaussian(window_size, 1.5).unsqueeze(1)
    two_d = one_d.mm(one_d.t()).float().unsqueeze(0).unsqueeze(0)
    return two_d.expand(channel, 1, window_size, window_size).contiguous()


class SSIM(nn.Module):
    def __init__(self, window_size: int = 11, size_average: bool = True) -> None:
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        _, channel, _, _ = img1.size()
        if channel != self.channel or self.window.dtype != img1.dtype or self.window.device != img1.device:
            self.window = create_window(self.window_size, channel).to(device=img1.device, dtype=img1.dtype)
            self.channel = channel
        window = self.window
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=channel)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2
        c1 = 0.01**2
        c2 = 0.03**2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_map.mean() if self.size_average else ssim_map.mean(1).mean(1).mean(1)


def calculate_dice(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> float:
    num_classes = logits.shape[1]
    preds = torch.argmax(logits, dim=1)
    dice_sum = 0.0
    valid_classes = 0
    for cls in range(1, num_classes):
        pred_mask = (preds == cls).float().view(-1)
        target_mask = (target == cls).float().view(-1)
        if target_mask.sum() == 0 and pred_mask.sum() == 0:
            continue
        inter = (pred_mask * target_mask).sum()
        union = pred_mask.sum() + target_mask.sum()
        dice_sum += ((2.0 * inter + smooth) / (union + smooth)).item()
        valid_classes += 1
    return dice_sum / valid_classes if valid_classes > 0 else 0.0


def scan_and_build_mappings(
    seg_paths_dict: dict[str, list[str]],
    atlas_filenames: list[str],
    num_subjects_to_scan: int = 5,
    subject_indices: list[int] | None = None,
) -> tuple[dict[str, dict[int, int]], dict[str, int]]:
    mappings = {}
    num_classes = {}
    for atlas_name in atlas_filenames:
        unique_labels = {0}
        if subject_indices is None:
            scan_paths = seg_paths_dict[atlas_name][: min(len(seg_paths_dict[atlas_name]), num_subjects_to_scan)]
        else:
            scan_paths = [seg_paths_dict[atlas_name][idx] for idx in subject_indices if idx < len(seg_paths_dict[atlas_name])]
        for path in scan_paths:
            data = np.asanyarray(nib.load(path).dataobj)
            unique_labels.update(np.unique(data).astype(int).tolist())
        sorted_labels = sorted(unique_labels)
        mappings[atlas_name] = {label: idx for idx, label in enumerate(sorted_labels)}
        num_classes[atlas_name] = len(sorted_labels)
    return mappings, num_classes


def _dataset_key_from_subject(subject: str) -> str:
    parts = subject.split("-")
    if len(parts) >= 2:
        return parts[1]
    return subject[:3]


def _build_stage1_datasets(config: dict) -> tuple[ConcatDataset, DataLoader, dict[str, int]]:
    data_dir = config["paths"]["data_dir"]
    atlas_names = config["data"]["atlas_names"]
    filename_map = config["data"]["atlas_filenames"]
    image_name = config["data"]["image_name"]
    subject_dirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])

    valid_img_paths = []
    valid_dataset_keys = []
    seg_paths_dict = {name: [] for name in atlas_names}
    for subject in subject_dirs:
        if len(valid_img_paths) >= config["data"]["num_subjects"]:
            break
        subj_root = os.path.join(data_dir, subject, "T1w")
        img_path = os.path.join(subj_root, image_name)
        current_paths = {}
        ok = os.path.exists(img_path)
        for atlas_name in atlas_names:
            atlas_path = os.path.join(subj_root, filename_map[atlas_name])
            if not os.path.exists(atlas_path):
                ok = False
                break
            current_paths[atlas_name] = atlas_path
        if ok:
            valid_img_paths.append(img_path)
            valid_dataset_keys.append(_dataset_key_from_subject(subject))
            for atlas_name, atlas_path in current_paths.items():
                seg_paths_dict[atlas_name].append(atlas_path)

    label_scan_subjects = int(config["data"].get("label_scan_subjects", min(5, len(valid_img_paths))))
    label_scan_subjects_per_dataset = config["data"].get("label_scan_subjects_per_dataset")
    scan_indices = None
    scan_desc = str(min(label_scan_subjects, len(valid_img_paths)))
    if label_scan_subjects_per_dataset is not None:
        per_dataset = int(label_scan_subjects_per_dataset)
        counts: dict[str, int] = {}
        scan_indices = []
        for idx, dataset_key in enumerate(valid_dataset_keys):
            if counts.get(dataset_key, 0) >= per_dataset:
                continue
            scan_indices.append(idx)
            counts[dataset_key] = counts.get(dataset_key, 0) + 1
        scan_desc = ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    print(f"[stage1] found {len(valid_img_paths)} subjects; scanning labels for LUT: {scan_desc}", flush=True)
    label_mappings, atlas_config = scan_and_build_mappings(
        seg_paths_dict,
        atlas_names,
        num_subjects_to_scan=min(label_scan_subjects, len(valid_img_paths)),
        subject_indices=scan_indices,
    )
    print(
        "[stage1] atlas classes: " + ", ".join(f"{name}={count}" for name, count in atlas_config.items()),
        flush=True,
    )
    split_idx = max(1, int(len(valid_img_paths) * config["data"]["train_ratio"]))
    train_imgs = valid_img_paths[:split_idx]
    train_segs = {name: paths[:split_idx] for name, paths in seg_paths_dict.items()}
    val_imgs = valid_img_paths[split_idx:] or valid_img_paths[-1:]
    val_segs = {name: paths[split_idx:] or paths[-1:] for name, paths in seg_paths_dict.items()}

    ds_args_train = dict(
        resize=(config["data"]["img_size"], config["data"]["img_size"]),
        mae_patch_size=config["data"]["patch_size"],
        mae_mask_ratio=config["data"]["mask_ratio"],
        recon_target_mode=config["data"].get("recon_target_mode", "neighbors"),
        bg_threshold=0.0,
        intensity_norm="zscore",
        edge_mode="reflect",
        cache_volumes=config["data"]["cache_volumes"],
    )
    ds_args_val = dict(
        resize=(config["data"]["img_size"], config["data"]["img_size"]),
        mae_patch_size=config["data"]["patch_size"],
        mae_mask_ratio=0.0,
        recon_target_mode=config["data"].get("recon_target_mode", "neighbors"),
        bg_threshold=0.0,
        intensity_norm="zscore",
        edge_mode="reflect",
        cache_volumes=config["data"]["cache_volumes"],
    )

    train_ax = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=label_mappings, axis="axial", **ds_args_train)
    shared_train_args = dict(ds_args_train)
    if ds_args_train["cache_volumes"]:
        # Avoid keeping three full copies of a multi-center 256^3 corpus in RAM.
        # The secondary datasets still build their axis-specific indices, then share axial caches.
        shared_train_args["cache_volumes"] = False
    shared_train_args["precomputed_vol_stats"] = train_ax.vol_stats
    shared_train_args["precomputed_vol_bboxes"] = train_ax.vol_bboxes
    train_cor = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=label_mappings, axis="coronal", **shared_train_args)
    train_sag = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=label_mappings, axis="sagittal", **shared_train_args)
    train_cor._vols = train_ax._vols
    train_sag._vols = train_ax._vols
    train_cor._seg_vols = train_ax._seg_vols
    train_sag._seg_vols = train_ax._seg_vols
    train_cor.cache_volumes = train_ax.cache_volumes
    train_sag.cache_volumes = train_ax.cache_volumes
    train_dataset = ConcatDataset([train_ax, train_cor, train_sag])

    val_ax = MRISelfSupervisedDataset(val_imgs, val_segs, label_mappings=label_mappings, axis="axial", **ds_args_val)
    shared_val_args = dict(ds_args_val)
    if ds_args_val["cache_volumes"]:
        shared_val_args["cache_volumes"] = False
    shared_val_args["precomputed_vol_stats"] = val_ax.vol_stats
    shared_val_args["precomputed_vol_bboxes"] = val_ax.vol_bboxes
    val_cor = MRISelfSupervisedDataset(val_imgs, val_segs, label_mappings=label_mappings, axis="coronal", **shared_val_args)
    val_sag = MRISelfSupervisedDataset(val_imgs, val_segs, label_mappings=label_mappings, axis="sagittal", **shared_val_args)
    val_cor._vols = val_ax._vols
    val_sag._vols = val_ax._vols
    val_cor._seg_vols = val_ax._seg_vols
    val_sag._seg_vols = val_ax._seg_vols
    val_cor.cache_volumes = val_ax.cache_volumes
    val_sag.cache_volumes = val_ax.cache_volumes
    val_dataset = ConcatDataset([val_ax, val_cor, val_sag])

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=max(1, config["training"]["num_workers"] // 2),
        pin_memory=True,
        drop_last=False,
    )
    return train_dataset, val_loader, atlas_config


def train_stage1_pretrain(config: dict) -> None:
    device = torch.device(config["training"]["device"])
    save_dir = ensure_dir(config["paths"]["save_dir"])
    train_dataset, val_loader, atlas_config = _build_stage1_datasets(config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )

    encoder = DinoConvNeXt(
        repo_or_dir=config["paths"]["dino_repo"],
        model_name=config["model"]["dino_model_name"],
        weight_path=config["paths"]["dino_weights"],
        fine_tune=True,
    )
    fpn = FPNNeck(config["model"]["encoder_channels"], config["model"]["fpn_out_channels"])
    decoder = WeakDecoderTrunk(config["model"]["fpn_out_channels"], config["model"]["decoder_channels"], final_scale=1)
    model = MultiTaskSlicePredictionModel(encoder, fpn, decoder, atlas_config=atlas_config, recon_channels=config["model"]["recon_channels"]).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
    steps_per_epoch = min(len(train_loader), int(config["training"].get("max_train_batches", len(train_loader))))
    total_steps = config["training"]["epochs"] * steps_per_epoch
    warmup_steps = int(total_steps * config["training"]["warmup_ratio"])
    min_lr_ratio = float(config["training"].get("min_lr_ratio", 0.05))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=True)
    ssim_loss_fn = SSIM(window_size=11).to(device)
    ce_loss_fn = nn.CrossEntropyLoss(ignore_index=-1).to(device)
    best_val = -1.0
    start_epoch = 0

    resume_checkpoint = config["paths"].get("resume_checkpoint")
    auto_resume = config["paths"].get("auto_resume", config["training"].get("auto_resume", False))
    if not resume_checkpoint and auto_resume:
        latest_checkpoint = save_dir / "latest_stage1_pretrain.pth"
        if latest_checkpoint.exists():
            resume_checkpoint = str(latest_checkpoint)
    if resume_checkpoint:
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if config["training"].get("resume_optimizer", True) and "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if config["training"].get("resume_scheduler", True) and "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if config["training"].get("resume_scaler", True) and "scaler_state" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_val = float(checkpoint.get("best_val_dice", checkpoint.get("val_dice", best_val)))
        if config["training"].get("reset_epoch_on_resume", False):
            start_epoch = 0
        print(f"Resumed Stage1 from {resume_checkpoint} at epoch {start_epoch}; best_val={best_val:.4f}")

    for epoch in range(start_epoch, config["training"]["epochs"]):
        model.train()
        metrics = {"recon_l1": 0.0, "recon_ssim": 0.0, "seg_loss": 0.0}
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Stage1 pretrain {epoch + 1}", leave=False)
        for step_idx, batch in enumerate(pbar):
            inp = batch["input"].to(device, non_blocking=True)
            tgt = batch["target"].to(device, non_blocking=True)
            seg_labels_dict = {k: v.to(device, non_blocking=True) for k, v in batch["seg_labels"].items()}
            optimizer.zero_grad()
            with autocast(enabled=True):
                pred_recon, seg_preds_dict = model(inp)
                l_l1 = F.l1_loss(pred_recon, tgt)
                pred_norm = torch.clamp((pred_recon + 5.0) / 10.0, 0, 1)
                tgt_norm = torch.clamp((tgt + 5.0) / 10.0, 0, 1)
                l_ssim = 1 - ssim_loss_fn(pred_norm, tgt_norm)
                loss_recon = config["training"]["lambda_l1"] * l_l1 + config["training"]["lambda_ssim"] * l_ssim
                loss_seg_total = 0.0
                valid_tasks = 0
                for atlas_name, pred_logits in seg_preds_dict.items():
                    if atlas_name in seg_labels_dict:
                        gt_mask = seg_labels_dict[atlas_name].squeeze(1)
                        loss_seg_total = loss_seg_total + ce_loss_fn(pred_logits, gt_mask)
                        valid_tasks += 1
                if valid_tasks > 0:
                    loss_seg_total = loss_seg_total / valid_tasks
                loss = loss_recon + config["training"]["lambda_seg"] * loss_seg_total
            if not torch.isfinite(loss):
                print(f"Warning: non-finite loss at epoch {epoch + 1}, step {step_idx + 1}; skipping batch")
                optimizer.zero_grad(set_to_none=True)
                if step_idx + 1 >= config["training"].get("max_train_batches", len(train_loader)):
                    break
                continue
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            metrics["recon_l1"] += l_l1.item()
            metrics["recon_ssim"] += l_ssim.item()
            metrics["seg_loss"] += loss_seg_total.item() if isinstance(loss_seg_total, torch.Tensor) else float(loss_seg_total)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if step_idx + 1 >= config["training"].get("max_train_batches", len(train_loader)):
                break

        model.eval()
        val_dice_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for val_idx, batch in enumerate(val_loader):
                inp = batch["input"].to(device, non_blocking=True)
                seg_labels_dict = {k: v.to(device, non_blocking=True) for k, v in batch["seg_labels"].items()}
                _, seg_preds_dict = model(inp)
                batch_sum = 0.0
                task_count = 0
                for atlas_name, pred_logits in seg_preds_dict.items():
                    if atlas_name in seg_labels_dict:
                        batch_sum += calculate_dice(pred_logits, seg_labels_dict[atlas_name].squeeze(1))
                        task_count += 1
                if task_count > 0:
                    val_dice_sum += batch_sum / task_count
                    val_steps += 1
                if val_idx + 1 >= config["training"].get("max_val_batches", len(val_loader)):
                    break
        val_dice = val_dice_sum / max(1, val_steps)
        print(
            f"Epoch {epoch + 1} | loss={total_loss / max(1, len(train_loader)):.4f} "
            f"| recon_l1={metrics['recon_l1'] / max(1, len(train_loader)):.4f} "
            f"| seg={metrics['seg_loss'] / max(1, len(train_loader)):.4f} "
            f"| val_dice={val_dice:.4f}"
        )
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "atlas_config": atlas_config,
                "val_dice": val_dice,
                "best_val_dice": max(best_val, val_dice),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
            },
            save_dir / "latest_stage1_pretrain.pth",
        )
        min_delta = float(config["training"].get("early_stop_min_delta", 0.0))
        improved = val_dice > best_val + min_delta
        if improved:
            best_val = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "atlas_config": atlas_config,
                    "best_val_dice": best_val,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                },
                save_dir / "best_stage1_pretrain.pth",
            )
            no_improve_epochs = 0
        else:
            no_improve_epochs = int(locals().get("no_improve_epochs", 0)) + 1
        patience = int(config["training"].get("early_stop_patience", 0) or 0)
        if patience > 0 and no_improve_epochs >= patience:
            print(
                f"Early stopping Stage1 at epoch {epoch + 1}: "
                f"best_val={best_val:.4f}, no_improve_epochs={no_improve_epochs}, "
                f"patience={patience}, min_delta={min_delta:.6f}"
            )
            break


def load_mae_encoder_weights(encoder: nn.Module, mae_ckpt_path: str) -> nn.Module:
    checkpoint = torch.load(mae_ckpt_path, map_location="cpu")
    state_dict = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    cleaned = {}
    for key, value in state_dict.items():
        key = key.replace("module.", "")
        if key.startswith("encoder."):
            cleaned[key.replace("encoder.", "")] = value
    encoder.load_state_dict(cleaned, strict=True)
    return encoder


def scan_single_atlas(mask_paths: list[str], atlas_name: str, num_scan: int = 5) -> tuple[dict[str, dict[int, int]], int]:
    unique_labels = {0}
    for path in mask_paths[: min(len(mask_paths), num_scan)]:
        if os.path.exists(path):
            data = np.asanyarray(nib.load(path).dataobj)
            unique_labels.update(np.unique(data).astype(int).tolist())
    sorted_labels = sorted(unique_labels)
    return {atlas_name: {label: idx for idx, label in enumerate(sorted_labels)}}, len(sorted_labels)


def train_stage1_finetune(config: dict) -> None:
    device = torch.device(config["training"]["device"])
    save_dir = ensure_dir(config["paths"]["save_dir"])
    atlas_name = config["data"]["atlas_name"]
    data_dir = config["paths"]["data_dir"]
    mask_dir = config["paths"]["mask_dir"]
    subject_dirs = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    valid_img_paths, valid_mask_paths = [], []
    for subj in subject_dirs:
        img_p = os.path.join(data_dir, subj, "T1w", config["data"]["image_name"])
        seg_p = os.path.join(mask_dir, subj, "T1w", f"{atlas_name}.nii.gz")
        if os.path.exists(img_p) and os.path.exists(seg_p):
            valid_img_paths.append(img_p)
            valid_mask_paths.append(seg_p)
        if len(valid_img_paths) >= config["data"]["num_train"] + config["data"]["num_val"]:
            break
    train_imgs = valid_img_paths[: config["data"]["num_train"]]
    val_imgs = valid_img_paths[config["data"]["num_train"] : config["data"]["num_train"] + config["data"]["num_val"]]
    train_segs = {atlas_name: valid_mask_paths[: config["data"]["num_train"]]}
    val_segs = {atlas_name: valid_mask_paths[config["data"]["num_train"] : config["data"]["num_train"] + config["data"]["num_val"]]}
    mapping, num_classes = scan_single_atlas(train_segs[atlas_name], atlas_name, num_scan=config["data"]["num_train"])

    ds_args = dict(
        resize=(config["data"]["img_size"], config["data"]["img_size"]),
        mae_patch_size=config["data"]["patch_size"],
        mae_mask_ratio=0.0,
        bg_threshold=0.0,
        intensity_norm="zscore",
        edge_mode="reflect",
        cache_volumes=config["data"]["cache_volumes"],
    )
    axis = config["data"]["axis"]
    if axis == "all":
        train_ax = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=mapping, axis="axial", **ds_args)
        train_cor = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=mapping, axis="coronal", **ds_args)
        train_sag = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=mapping, axis="sagittal", **ds_args)
        train_cor._vols = train_ax._vols
        train_sag._vols = train_ax._vols
        train_cor._seg_vols = train_ax._seg_vols
        train_sag._seg_vols = train_ax._seg_vols
        train_dataset = ConcatDataset([train_ax, train_cor, train_sag])
    else:
        train_dataset = MRISelfSupervisedDataset(train_imgs, train_segs, label_mappings=mapping, axis=axis, **ds_args)

    val_dataset = MRISelfSupervisedDataset(val_imgs, val_segs, label_mappings=mapping, axis="axial", **ds_args)
    train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True, num_workers=config["training"]["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=max(1, config["training"]["num_workers"] // 2), pin_memory=True)

    encoder = DinoConvNeXt(config["paths"]["dino_repo"], config["model"]["dino_model_name"], fine_tune=True)
    encoder = load_mae_encoder_weights(encoder, config["paths"]["mae_weights"])
    model = ConvNeXtUNet(encoder, encoder_channels=config["model"]["encoder_channels"], num_classes=num_classes).to(device)
    optimizer = optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": config["training"]["lr"] * 0.1},
            {"params": [p for name, p in model.named_parameters() if "encoder" not in name], "lr": config["training"]["lr"]},
        ],
        weight_decay=1e-4,
    )
    scaler = GradScaler()
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    best_dice = 0.0

    for epoch in range(config["training"]["epochs"]):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Stage1 finetune {epoch + 1}", leave=False)
        for batch in pbar:
            imgs = batch["input"].to(device)
            masks = batch["seg_labels"][atlas_name].squeeze(1).to(device)
            optimizer.zero_grad()
            with autocast():
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        val_dice_sum = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["input"].to(device)
                masks = batch["seg_labels"][atlas_name].squeeze(1).to(device)
                logits = model(imgs)
                val_dice_sum += calculate_dice(logits, masks)
                val_steps += 1
        val_dice = val_dice_sum / max(1, val_steps)
        print(f"Epoch {epoch + 1}: train_loss={running / max(1, len(train_loader)):.4f} | val_dice={val_dice:.4f}")
        torch.save({"model_state": model.state_dict(), "mapping": mapping, "val_dice": val_dice}, save_dir / "latest_stage1_finetune.pth")
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model_state": model.state_dict(), "mapping": mapping, "best_dice": best_dice}, save_dir / "best_stage1_finetune.pth")


def extract_stage1_features(config: dict) -> None:
    def normalize_slice(sl: np.ndarray, stats: dict[str, float], method: str) -> np.ndarray:
        x = sl.astype(np.float32, copy=False)
        if stats.get("clip_low") is not None and stats["clip_high"] > stats["clip_low"]:
            x = np.clip(x, stats["clip_low"], stats["clip_high"])
        if method == "zscore":
            x = (x - stats["mean"]) / (stats["std"] + 1e-6)
            x = np.clip(x, -5, 5)
        elif method == "minmax" and stats["max"] > stats["min"]:
            x = (x - stats["min"]) / (stats["max"] - stats["min"] + 1e-6)
        return x

    def center_crop_pad(arr: np.ndarray, out_size: tuple[int, int], mode: str = "reflect") -> np.ndarray:
        target_h, target_w = out_size
        cur_h, cur_w = arr.shape
        if cur_h > target_h:
            start_h = (cur_h - target_h) // 2
            arr = arr[start_h : start_h + target_h, :]
            cur_h = arr.shape[0]
        if cur_w > target_w:
            start_w = (cur_w - target_w) // 2
            arr = arr[:, start_w : start_w + target_w]
            cur_w = arr.shape[1]
        pad_top = max(0, (target_h - cur_h) // 2)
        pad_bottom = max(0, target_h - cur_h - pad_top)
        pad_left = max(0, (target_w - cur_w) // 2)
        pad_right = max(0, target_w - cur_w - pad_left)
        if pad_top or pad_bottom or pad_left or pad_right:
            arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), mode=mode)
        return arr

    nii_path = config["paths"]["nii"]
    out_dir = ensure_dir(config["paths"]["out_dir"])
    device = torch.device(config["runtime"]["device"])
    img = nib.load(nii_path)
    vol = img.get_fdata(dtype=np.float32)
    vals = vol[np.abs(vol) > 0]
    if vals.size == 0:
        vals = vol.ravel()
    lo, hi = np.percentile(vals, [1.0, 99.0])
    vals_clipped = np.clip(vals, lo, hi) if hi > lo else vals
    stats = {
        "clip_low": float(lo),
        "clip_high": float(hi),
        "mean": float(vals_clipped.mean()),
        "std": float(vals_clipped.std()) if vals_clipped.size > 0 else 1.0,
        "min": float(vals_clipped.min()),
        "max": float(vals_clipped.max()),
    }

    plane = config["data"]["plane"]
    resize = tuple(config["data"]["resize"])
    raw_slices = []
    if plane == "axial":
        raw_slices = [np.ascontiguousarray(vol[:, :, z]) for z in range(vol.shape[2])]
    elif plane == "coronal":
        raw_slices = [np.ascontiguousarray(vol[:, y, :]) for y in range(vol.shape[1])]
    else:
        raw_slices = [np.ascontiguousarray(vol[x, :, :]) for x in range(vol.shape[0])]

    processed = []
    for sl in raw_slices:
        sl = normalize_slice(sl, stats, config["data"]["intensity_norm"])
        sl = center_crop_pad(sl, resize, mode="reflect")
        processed.append(torch.from_numpy(sl).float().unsqueeze(0).repeat(3, 1, 1))
    tensor_all = torch.stack(processed, dim=0)

    encoder = DinoConvNeXt(config["paths"]["repo"], config["model"]["dino_model_name"], fine_tune=False)
    fpn = FPNNeck(config["model"]["encoder_channels"], config["model"]["fpn_out_channels"])
    checkpoint = torch.load(config["paths"]["weights"], map_location="cpu")
    state = checkpoint.get("model_state", checkpoint)
    encoder_state = {k.replace("module.encoder.", "").replace("encoder.", ""): v for k, v in state.items() if "encoder." in k}
    fpn_state = {k.replace("module.fpn_neck.", "").replace("fpn_neck.", ""): v for k, v in state.items() if "fpn_neck." in k}
    encoder.load_state_dict(encoder_state, strict=False)
    fpn.load_state_dict(fpn_state, strict=False)
    encoder.to(device).eval()
    fpn.to(device).eval()

    outputs = []
    with torch.no_grad():
        for i in range(0, tensor_all.size(0), config["runtime"]["chunk_size"]):
            batch = tensor_all[i : i + config["runtime"]["chunk_size"]].to(device)
            feats = fpn(encoder(batch))
            outputs.append(feats.cpu())
    features = torch.cat(outputs, dim=0)
    base_name = os.path.basename(nii_path).split(".")[0]
    save_path = out_dir / f"{base_name}_features_{plane}_{resize[0]}.pt"
    torch.save(features, save_path)
    print(f"Saved stage1 features to {save_path}")
