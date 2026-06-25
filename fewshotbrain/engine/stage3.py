from __future__ import annotations

import math
import csv
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm

from fewshotbrain.data.oneshot import OneShotFeatureDataset, scan_and_build_lut
from fewshotbrain.engine.losses import (
    DiceFocalLoss,
    compute_macro_dice_from_labels,
    outside_brain_foreground_penalty,
)
from fewshotbrain.models.segmentor import MultiAtlasOneShotSegmentor3D, SuperResRefinementModule
from fewshotbrain.utils.io import ensure_dir


class CachedRefinerDataset(Dataset):
    def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.items[idx]


def _outside_fg_ratio(pred: torch.Tensor, brain_mask: torch.Tensor) -> float:
    pred_fg = pred > 0
    pred_fg_total = int(pred_fg.sum().item())
    if pred_fg_total == 0:
        return 0.0
    outside_fg = int((pred_fg & (brain_mask == 0)).sum().item())
    return float(outside_fg / pred_fg_total)


def _cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def _load_matching_refiner_weights(
    refiner: SuperResRefinementModule,
    checkpoint_path: str,
    atlas_name: str,
    current_mapping: dict[int, int] | None = None,
) -> tuple[int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    allow_head = True
    old_mapping: dict[int, int] | None = None
    new_mapping: dict[int, int] | None = None
    checkpoint_mapping = checkpoint.get("mapping")
    if checkpoint_mapping is not None and current_mapping is not None:
        old_mapping = {int(key): int(value) for key, value in checkpoint_mapping.items()}
        new_mapping = {int(key): int(value) for key, value in current_mapping.items()}
        allow_head = old_mapping == new_mapping

    if "refiner_state_dict" in checkpoint:
        state = checkpoint["refiner_state_dict"]
    else:
        state = checkpoint.get("model", checkpoint)
        safe_name = atlas_name.replace(".", "_")
        prefix = f"refiners.{safe_name}."
        state = {
            clean_key[len(prefix) :]: value
            for key, value in state.items()
            if (clean_key := key.replace("module.", "")).startswith(prefix)
        }

    current = refiner.state_dict()
    matched = {
        key.replace("module.", ""): value
        for key, value in state.items()
        if key.replace("module.", "") in current and current[key.replace("module.", "")].shape == value.shape
        and (allow_head or not key.replace("module.", "").startswith("head."))
    }
    remapped_head_tensors = 0
    if not allow_head and old_mapping is not None and new_mapping is not None:
        for head_key in ("head.weight", "head.bias"):
            source = state.get(head_key)
            if source is None or head_key not in current or source.ndim < 1 or current[head_key].ndim < 1:
                continue
            if source.shape[1:] != current[head_key].shape[1:]:
                continue
            remapped = current[head_key].clone()
            remapped_classes = 0
            for raw_label, old_index in old_mapping.items():
                new_index = new_mapping.get(raw_label)
                if new_index is None:
                    continue
                if 0 <= old_index < source.shape[0] and 0 <= new_index < remapped.shape[0]:
                    remapped[new_index] = source[old_index]
                    remapped_classes += 1
            if remapped_classes > 0:
                matched[head_key] = remapped
                remapped_head_tensors += 1
        if remapped_head_tensors:
            common_labels = len(set(old_mapping).intersection(new_mapping))
            print(f"[stage3] remapped refiner head by raw labels for {common_labels} common labels")
    refiner.load_state_dict(matched, strict=False)
    return len(matched), len(current)


def _cache_refiner_patches(
    *,
    config: dict,
    model: MultiAtlasOneShotSegmentor3D,
    dataset: OneShotFeatureDataset,
    num_cached_patches: int,
    progress_desc: str,
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    if len(dataset) == 0:
        return []

    cache_workers = int(config["training"].get("cache_num_workers", 0))
    pin_memory = device.type == "cuda"
    use_amp = bool(config["training"].get("amp", True)) and device.type == "cuda"
    cache_feature_dtype = str(config["training"].get("cache_feature_dtype", "float16")).lower()

    sampler = RandomSampler(
        dataset,
        replacement=True,
        num_samples=max(num_cached_patches, num_cached_patches * 2),
    )
    loader = DataLoader(
        dataset,
        batch_size=config["training"]["cache_batch_size"],
        sampler=sampler,
        num_workers=cache_workers,
        pin_memory=pin_memory,
        persistent_workers=cache_workers > 0,
        shuffle=False,
        drop_last=False,
    )
    iterator = _cycle(loader)
    cached_items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    model.eval()
    with torch.inference_mode():
        amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        pbar = tqdm(total=num_cached_patches, desc=progress_desc, leave=False)
        while len(cached_items) < num_cached_patches:
            batch = next(iterator)
            q_feat = batch["query_feat"].to(device, non_blocking=pin_memory).float()
            s_feat = batch["support_feat"].to(device, non_blocking=pin_memory).float()
            s_mask = batch["support_mask"].to(device, non_blocking=pin_memory).long()
            q_img = batch["query_img"]
            q_mask = batch["query_mask"]
            q_brain_mask = batch["query_brain_mask"]

            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                decoded = model.match(q_feat, s_feat, s_mask)

            needed = num_cached_patches - len(cached_items)
            for i in range(min(needed, decoded.shape[0])):
                if cache_feature_dtype == "float16":
                    decoded_item = decoded[i].half().cpu()
                    image_item = q_img[i].half().cpu()
                else:
                    decoded_item = decoded[i].float().cpu()
                    image_item = q_img[i].float().cpu()
                cached_items.append((decoded_item, image_item, q_mask[i].long(), q_brain_mask[i].to(torch.uint8)))
                pbar.update(1)
        pbar.close()
    return cached_items


def train_stage3(config: dict) -> None:
    device = torch.device(config["training"]["device"])
    save_dir = ensure_dir(config["paths"]["save_dir"])
    atlas_name = config["data"]["atlas_name"]
    mapping, num_classes = scan_and_build_lut(
        config["paths"]["data_dir"],
        atlas_name,
        num_scan=config["data"]["label_scan_subjects"],
    )

    full_ds = OneShotFeatureDataset(
        feature_dir=config["paths"]["feature_dir"],
        atlas_dir=config["paths"]["data_dir"],
        atlas_name=atlas_name,
        image_name=config["data"]["image_name"],
        label_mapping=mapping,
        crop_size_feat=tuple(config["data"]["crop_size_feat"]),
        img_size=config["data"]["img_size"],
        cache_masks=config["data"]["cache_masks"],
        cache_images=config["data"]["preload_to_ram"],
    )

    subject_ids = full_ds.get_subject_ids()
    total_shots = config["data"]["num_train_shots"] + config["data"]["num_val_shots"]
    if len(subject_ids) < total_shots:
        raise ValueError(f"Need {total_shots} subjects but found {len(subject_ids)}")

    selected_ids = subject_ids[:total_shots]
    train_subject_ids = selected_ids[: config["data"]["num_train_shots"]]
    val_subject_ids = selected_ids[config["data"]["num_train_shots"] :]
    train_ids = set(train_subject_ids)
    val_ids = set(val_subject_ids)

    train_ds = OneShotFeatureDataset(
        feature_dir=config["paths"]["feature_dir"],
        atlas_dir=config["paths"]["data_dir"],
        atlas_name=atlas_name,
        image_name=config["data"]["image_name"],
        label_mapping=mapping,
        crop_size_feat=tuple(config["data"]["crop_size_feat"]),
        img_size=config["data"]["img_size"],
        cache_masks=config["data"]["cache_masks"],
        cache_images=config["data"]["preload_to_ram"],
        allowed_subject_ids=train_ids,
    )
    val_ds = OneShotFeatureDataset(
        feature_dir=config["paths"]["feature_dir"],
        atlas_dir=config["paths"]["data_dir"],
        atlas_name=atlas_name,
        image_name=config["data"]["image_name"],
        label_mapping=mapping,
        crop_size_feat=tuple(config["data"]["crop_size_feat"]),
        img_size=config["data"]["img_size"],
        cache_masks=config["data"]["cache_masks"],
        cache_images=config["data"]["preload_to_ram"],
        allowed_subject_ids=val_ids,
    ) if val_ids else None

    ckpt = torch.load(config["paths"]["pretrained_ckpt"], map_location="cpu")
    model_cfg = dict(ckpt.get("model_config", {}))
    model_cfg.update(config["model"])
    backbone = MultiAtlasOneShotSegmentor3D(
        atlas_config={atlas_name: num_classes},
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
    state_dict = ckpt.get("model", ckpt)
    cleaned = {key.replace("module.", ""): value for key, value in state_dict.items() if "refiners" not in key}
    backbone.load_state_dict(cleaned, strict=False)
    backbone.to(device)

    cached_train = _cache_refiner_patches(
        config=config,
        model=backbone,
        dataset=train_ds,
        num_cached_patches=int(config["training"]["num_cached_patches"]),
        progress_desc="Cache train patches",
        device=device,
    )
    default_val_cached = max(32, int(config["training"]["num_cached_patches"]) // 8)
    num_val_cached_patches = int(config["training"].get("num_val_cached_patches", default_val_cached))
    cached_val = _cache_refiner_patches(
        config=config,
        model=backbone,
        dataset=val_ds,
        num_cached_patches=num_val_cached_patches,
        progress_desc="Cache val patches",
        device=device,
    ) if val_ds is not None and num_val_cached_patches > 0 else []

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    refiner = SuperResRefinementModule(
        in_channels=model_cfg["adapter_dim"],
        num_classes=num_classes,
        base_filters=int(model_cfg.get("refiner_base_filters", 16)),
    ).to(device)
    init_refiner_ckpt = config["paths"].get("init_refiner_ckpt")
    if init_refiner_ckpt:
        loaded, total = _load_matching_refiner_weights(refiner, init_refiner_ckpt, atlas_name, mapping)
        print(f"[stage3] initialized refiner from {init_refiner_ckpt}: loaded {loaded}/{total} tensors")

    optimizer = optim.AdamW(
        refiner.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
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
    apply_val_brainmask = bool(config["training"].get("apply_val_brainmask", False))

    pin_memory = device.type == "cuda"
    train_workers = int(config["training"].get("train_num_workers", 0))
    val_workers = int(config["training"].get("val_num_workers", train_workers))
    val_batch_size = int(config["training"].get("val_batch_size", config["training"]["train_batch_size"]))

    train_loader = DataLoader(
        CachedRefinerDataset(cached_train),
        batch_size=config["training"]["train_batch_size"],
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin_memory,
        persistent_workers=train_workers > 0,
    )
    val_loader = DataLoader(
        CachedRefinerDataset(cached_val),
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_memory,
        persistent_workers=val_workers > 0,
    ) if cached_val else None

    use_amp = bool(config["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    val_interval = int(config["training"].get("val_interval", 1))
    if device.type == "cuda" and bool(config["training"].get("cudnn_benchmark", True)):
        torch.backends.cudnn.benchmark = True

    best_train_loss = float("inf")
    best_val_loss = float("inf")
    best_val_dice = -1.0
    metrics_csv = Path(save_dir) / "metrics.csv"
    if not metrics_csv.exists():
        with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_outside_fg_ratio"])
    for epoch in range(config["training"]["epochs"]):
        refiner.train()
        train_running = 0.0
        train_steps = 0
        pbar = tqdm(train_loader, desc=f"Refiner {epoch + 1}", leave=False)
        skipped_train_steps = 0
        for feat, img, mask, brain_mask in pbar:
            feat = feat.to(device, non_blocking=pin_memory)
            img = img.to(device, non_blocking=pin_memory)
            mask = mask.to(device, non_blocking=pin_memory).long()
            brain_mask = brain_mask.to(device, non_blocking=pin_memory).long()
            if not use_amp:
                feat = feat.float()
                img = img.float()

            optimizer.zero_grad(set_to_none=True)
            amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = refiner(feat, img)
                base_loss, _, _ = criterion(logits.float(), mask)
                bg_penalty = outside_brain_foreground_penalty(logits.float(), brain_mask)
                loss = base_loss + bg_penalty_weight * bg_penalty

            if not torch.isfinite(loss):
                skipped_train_steps += 1
                continue

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_running += loss.item()
            train_steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", bgpen=f"{bg_penalty.item():.4f}")

        train_loss = train_running / max(1, train_steps)
        val_loss = math.nan
        val_dice = math.nan
        val_outside_fg_ratio = math.nan
        if skipped_train_steps > 0:
            print(f"[warn] Stage3 epoch {epoch + 1}: skipped {skipped_train_steps} non-finite train steps")

        if val_loader is not None and (epoch + 1) % val_interval == 0:
            refiner.eval()
            val_running = 0.0
            val_dice_running = 0.0
            val_outside_fg_running = 0.0
            val_steps = 0
            val_batches = 0
            skipped_val_steps = 0
            with torch.inference_mode():
                amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
                for feat, img, mask, brain_mask in val_loader:
                    feat = feat.to(device, non_blocking=pin_memory)
                    img = img.to(device, non_blocking=pin_memory)
                    mask = mask.to(device, non_blocking=pin_memory).long()
                    brain_mask = brain_mask.to(device, non_blocking=pin_memory).long()
                    if not use_amp:
                        feat = feat.float()
                        img = img.float()
                    with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                        logits = refiner(feat, img)
                        base_loss, _, _ = criterion(logits.float(), mask)
                        bg_penalty = outside_brain_foreground_penalty(logits.float(), brain_mask)
                        loss = base_loss + bg_penalty_weight * bg_penalty
                    if not torch.isfinite(loss):
                        skipped_val_steps += 1
                        continue
                    val_running += loss.item()
                    val_batches += 1
                    preds = torch.argmax(logits, dim=1).cpu().short()
                    brain_mask_cpu = brain_mask.cpu().short()
                    if apply_val_brainmask:
                        preds = preds.clone()
                        preds[brain_mask_cpu == 0] = 0
                    for i in range(preds.shape[0]):
                        val_dice_running += compute_macro_dice_from_labels(preds[i], mask[i].cpu(), num_classes)
                        val_outside_fg_running += _outside_fg_ratio(preds[i], brain_mask_cpu[i])
                    val_steps += preds.shape[0]
            val_loss = val_running / max(1, val_batches)
            val_dice = val_dice_running / max(1, val_steps)
            val_outside_fg_ratio = val_outside_fg_running / max(1, val_steps)
            if skipped_val_steps > 0:
                print(f"[warn] Stage3 epoch {epoch + 1}: skipped {skipped_val_steps} non-finite val steps")

        print(
            f"Epoch {epoch + 1} refiner train_loss: {train_loss:.4f} "
            f"| val_loss: {val_loss:.4f} | val_dice: {val_dice:.4f} "
            f"| val_outside_fg_ratio: {val_outside_fg_ratio:.4f}"
        )
        with metrics_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([epoch + 1, train_loss, val_loss, val_dice, val_outside_fg_ratio])
        torch.save(
            {
                "epoch": epoch,
                "refiner_state_dict": refiner.state_dict(),
                "mapping": mapping,
                "config": {atlas_name: num_classes},
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_dice": val_dice,
                "val_outside_fg_ratio": val_outside_fg_ratio,
                "train_subject_ids": list(train_subject_ids),
                "val_subject_ids": list(val_subject_ids),
                "selected_subject_ids": list(selected_ids),
            },
            save_dir / "latest_stage3.pth",
        )

        has_val_metric = not math.isnan(val_dice)
        if has_val_metric:
            is_better = (val_dice > best_val_dice + 1e-6) or (
                abs(val_dice - best_val_dice) <= 1e-6 and val_loss < best_val_loss
            )
            if is_better:
                best_val_dice = val_dice
                best_val_loss = val_loss
        else:
            is_better = train_loss < best_train_loss
            if is_better:
                best_train_loss = train_loss

        if is_better:
            torch.save(
                {
                    "epoch": epoch,
                    "refiner_state_dict": refiner.state_dict(),
                    "mapping": mapping,
                    "config": {atlas_name: num_classes},
                    "best_train_loss": train_loss if not has_val_metric else math.nan,
                    "best_val_loss": best_val_loss if has_val_metric else math.nan,
                    "best_val_dice": best_val_dice if has_val_metric else math.nan,
                    "val_outside_fg_ratio": val_outside_fg_ratio,
                    "train_subject_ids": list(train_subject_ids),
                    "val_subject_ids": list(val_subject_ids),
                    "selected_subject_ids": list(selected_ids),
                },
                save_dir / "best_stage3.pth",
            )
