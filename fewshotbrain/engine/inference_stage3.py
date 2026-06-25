from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from fewshotbrain.data.oneshot import load_nii_data, normalize_image, process_geometry
from fewshotbrain.models.segmentor import MultiAtlasOneShotSegmentor3D, SuperResRefinementModule
from fewshotbrain.utils.io import ensure_dir


@dataclass
class SubjectVolume:
    feat: torch.Tensor
    img: torch.Tensor
    image_brain_mask: torch.Tensor
    coord: torch.Tensor
    mask: torch.Tensor | None
    affine: np.ndarray


def _subject_feature_path(feature_dir: str | Path, subject_id: str) -> Path:
    feature_root = Path(feature_dir)
    matches = sorted(feature_root.glob(f"{subject_id}*.npy"))
    if not matches:
        raise FileNotFoundError(f"No feature file found for subject {subject_id} in {feature_root}")
    return matches[0]


def _bbox_coord_from_brain_mask(brain_mask: np.ndarray, feat_shape: tuple[int, int, int]) -> torch.Tensor:
    depth, feat_h, feat_w = (int(v) for v in feat_shape)
    coords = np.argwhere(brain_mask > 0)
    if coords.size == 0:
        z_min, y_min, x_min = 0.0, 0.0, 0.0
        z_max = max(1.0, depth - 1.0)
        y_max = max(1.0, brain_mask.shape[1] - 1.0)
        x_max = max(1.0, brain_mask.shape[2] - 1.0)
    else:
        z_min, y_min, x_min = coords.min(axis=0).astype(np.float32).tolist()
        z_max, y_max, x_max = coords.max(axis=0).astype(np.float32).tolist()

    scale_y = float(brain_mask.shape[1]) / max(1, feat_h)
    scale_x = float(brain_mask.shape[2]) / max(1, feat_w)
    z_axis = np.arange(depth, dtype=np.float32)
    y_axis = (np.arange(feat_h, dtype=np.float32) + 0.5) * scale_y - 0.5
    x_axis = (np.arange(feat_w, dtype=np.float32) + 0.5) * scale_x - 0.5

    def normalize(axis: np.ndarray, lo: float, hi: float) -> np.ndarray:
        denom = max(1.0, float(hi - lo))
        return np.clip(((axis - float(lo)) / denom) * 2.0 - 1.0, -1.5, 1.5)

    z_norm = normalize(z_axis, z_min, z_max)
    y_norm = normalize(y_axis, y_min, y_max)
    x_norm = normalize(x_axis, x_min, x_max)
    zz, yy, xx = np.meshgrid(z_norm, y_norm, x_norm, indexing="ij")
    coord = np.stack([xx, yy, zz], axis=0).astype(np.float32, copy=False)
    return torch.from_numpy(coord).float()


def load_subject_volume(
    subject_id: str,
    feature_dir: str | Path,
    data_dir: str | Path,
    image_name: str,
    img_size: int,
    mapping: dict[int, int] | None = None,
    mask_name: str | None = None,
    label_encoding: str = "auto",
) -> SubjectVolume:
    subject_id = str(subject_id)
    feat_path = _subject_feature_path(feature_dir, subject_id)
    feat = np.load(feat_path, mmap_mode="r")
    feat_tensor = torch.from_numpy(feat.copy()).permute(3, 0, 1, 2).float()

    image_path = Path(data_dir) / subject_id / "T1w" / image_name
    image_nii = nib.load(str(image_path))
    raw_img = image_nii.get_fdata(dtype=np.float32)
    original_affine = image_nii.affine.copy()
    h_in, w_in, _ = raw_img.shape
    offset_h = (h_in - img_size) // 2 if h_in > img_size else -((img_size - h_in) // 2)
    offset_w = (w_in - img_size) // 2 if w_in > img_size else -((img_size - w_in) // 2)
    affine = original_affine.copy()
    affine[:3, 3] += affine[:3, :3].dot([offset_h, offset_w, 0])

    aligned_img = process_geometry(raw_img, (img_size, img_size), is_mask=False)
    brain_np = (aligned_img > 0).astype(np.uint8)
    image_brain_mask = torch.from_numpy(brain_np)
    coord_tensor = _bbox_coord_from_brain_mask(brain_np, tuple(int(v) for v in feat.shape[:3]))
    img_tensor = torch.from_numpy(normalize_image(aligned_img)).float().unsqueeze(0)

    mask_tensor = None
    if mask_name is not None:
        mask_path = Path(data_dir) / subject_id / "T1w" / mask_name
        raw_mask = load_nii_data(mask_path, dtype=np.int16)
        aligned_mask = process_geometry(raw_mask, (img_size, img_size), is_mask=True)
        if mapping is not None:
            unique_labels = np.unique(aligned_mask)
            contiguous_values = set(mapping.values())
            labels_are_contiguous = (
                unique_labels.size > 0
                and int(unique_labels.max()) < len(mapping)
                and all(int(label) in contiguous_values for label in unique_labels.tolist())
            )
            encoding = label_encoding
            if encoding == "auto":
                encoding = "contiguous" if labels_are_contiguous else "raw"
            if encoding == "raw":
                lut = np.full(max(mapping.keys()) + 1, -1, dtype=np.int64)
                for raw_label, mapped_label in mapping.items():
                    lut[raw_label] = mapped_label
                mapped_mask = np.full(aligned_mask.shape, -1, dtype=np.int64)
                valid = (aligned_mask >= 0) & (aligned_mask < len(lut))
                mapped_mask[valid] = lut[aligned_mask[valid]]
                unknown = mapped_mask < 0
                if np.any(unknown):
                    unknown_labels = np.unique(aligned_mask[unknown]).astype(int).tolist()
                    raise ValueError(
                        f"Support mask {mask_path} contains raw labels not present in LUT: {unknown_labels[:20]}"
                    )
                aligned_mask = mapped_mask
            elif encoding == "contiguous":
                aligned_mask = aligned_mask.astype(np.int64, copy=False)
                aligned_mask[aligned_mask >= len(mapping)] = 0
            else:
                raise ValueError(f"Unknown label_encoding={label_encoding!r}; expected auto/raw/contiguous.")
        mask_tensor = torch.from_numpy(aligned_mask).long()

    return SubjectVolume(
        feat=feat_tensor,
        img=img_tensor,
        image_brain_mask=image_brain_mask,
        coord=coord_tensor,
        mask=mask_tensor,
        affine=affine,
    )


def _infer_mask_encoder_config(model_cfg: dict, ckpt: dict) -> dict:
    state = ckpt.get("model", ckpt)
    inferred = dict(model_cfg)
    if "mask_encoder_type" not in inferred:
        if any(key.replace("module.", "").startswith("matcher.mask_encoder.embedding.") for key in state):
            inferred["mask_encoder_type"] = "embedding"
        else:
            inferred["mask_encoder_type"] = "scalar"
    if inferred["mask_encoder_type"] == "embedding" and "max_mask_labels" not in inferred:
        for key, value in state.items():
            clean_key = key.replace("module.", "")
            if clean_key == "matcher.mask_encoder.embedding.weight":
                inferred["max_mask_labels"] = int(value.shape[0])
                break
    return inferred


def _infer_stage2_model_config(model_cfg: dict, ckpt: dict) -> dict:
    inferred = dict(ckpt.get("model_config", {}))
    inferred.update(model_cfg)
    state = ckpt.get("model", ckpt)
    if "use_adapter" not in inferred:
        inferred["use_adapter"] = any(key.replace("module.", "").startswith("adapter.") for key in state)
    return _infer_mask_encoder_config(inferred, ckpt)


def build_stage3_inference_model(config: dict, ckpt: dict, atlas_name: str, num_classes: int, device: torch.device):
    model_cfg = _infer_stage2_model_config(config["model"], ckpt)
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
    backbone_state = ckpt.get("model", ckpt)
    cleaned = {key.replace("module.", ""): value for key, value in backbone_state.items() if "refiners" not in key}
    backbone.load_state_dict(cleaned, strict=False)
    backbone.to(device).eval()

    refiner = SuperResRefinementModule(
        in_channels=model_cfg["adapter_dim"],
        num_classes=num_classes,
        base_filters=int(model_cfg.get("refiner_base_filters", 16)),
    ).to(device)
    return backbone, refiner


def load_backbone_and_refiner(config: dict, device: torch.device):
    finetune_ckpt = torch.load(config["paths"]["finetune_ckpt"], map_location="cpu")
    atlas_name = next(iter(finetune_ckpt["config"].keys()))
    mapping = finetune_ckpt["mapping"]
    num_classes = len(mapping)

    backbone_ckpt = torch.load(config["paths"]["backbone_ckpt"], map_location="cpu")
    backbone, refiner = build_stage3_inference_model(config, backbone_ckpt, atlas_name, num_classes, device)
    refiner.load_state_dict(finetune_ckpt["refiner_state_dict"])
    refiner.to(device).eval()
    return backbone, refiner, mapping, atlas_name


def _sliding_positions(size: int, patch: int, stride: int) -> list[int]:
    coords = list(range(0, max(1, size - patch + 1), stride))
    if not coords:
        return [0]
    if coords[-1] != size - patch:
        coords.append(size - patch)
    return coords


def _as_3tuple(value: int | tuple[int, int, int] | list[int], name: str) -> tuple[int, int, int]:
    if isinstance(value, int):
        return value, value, value
    if isinstance(value, (tuple, list)) and len(value) == 3:
        return int(value[0]), int(value[1]), int(value[2])
    raise ValueError(f"{name} must be an int or a 3-item sequence, got {value!r}")


def compute_decoded_feature_volume(
    backbone: MultiAtlasOneShotSegmentor3D,
    query_feat: torch.Tensor,
    support_feat: torch.Tensor,
    support_mask: torch.Tensor,
    patch_size: tuple[int, int, int],
    stride: tuple[int, int, int],
    device: torch.device,
    amp: bool = True,
    lowmem_support: bool = True,
    sw_batch_size: int = 1,
    query_coord: torch.Tensor | None = None,
    support_coord: torch.Tensor | None = None,
) -> torch.Tensor:
    backbone.eval()
    query_feat = query_feat.to(device, non_blocking=True)
    support_feat = support_feat.to(device, non_blocking=True)
    support_mask = support_mask.to(device, non_blocking=True)
    query_coord = query_coord.to(device, non_blocking=True) if query_coord is not None else None
    support_coord = support_coord.to(device, non_blocking=True) if support_coord is not None else None

    support_memory = None
    if not lowmem_support:
        support_coord_batch = support_coord.unsqueeze(0) if support_coord is not None else None
        _, support_memory = backbone.encode_support(
            support_feat.unsqueeze(0),
            support_mask.unsqueeze(0),
            s_coord=support_coord_batch,
        )
        support_memory = support_memory.squeeze(0)

    _, depth, height, width = query_feat.shape
    pz, py, px = patch_size
    sz, sy, sx = stride

    decoded_acc = torch.zeros((backbone.adapter_dim, depth, height, width), device=device, dtype=torch.float32)
    count_map = torch.zeros((1, depth, height, width), device=device, dtype=torch.float32)

    z_positions = _sliding_positions(depth, pz, sz)
    y_positions = _sliding_positions(height, py, sy)
    x_positions = _sliding_positions(width, px, sx)

    coords = [(z, y, x) for z in z_positions for y in y_positions for x in x_positions]
    batch_size = max(1, int(sw_batch_size))
    with torch.inference_mode():
        amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            q_patches = []
            s_patches = []
            s_mask_patches = []
            q_coord_patches = []
            s_coord_patches = []
            s_memory_patches = []
            for z, y, x in batch_coords:
                q_patches.append(query_feat[:, z : z + pz, y : y + py, x : x + px])
                if query_coord is not None:
                    q_coord_patches.append(query_coord[:, z : z + pz, y : y + py, x : x + px])
                if lowmem_support:
                    s_patches.append(support_feat[:, z : z + pz, y : y + py, x : x + px])
                    s_mask_patches.append(support_mask[z : z + pz, y * 4 : y * 4 + py * 4, x * 4 : x * 4 + px * 4])
                    if support_coord is not None:
                        s_coord_patches.append(support_coord[:, z : z + pz, y : y + py, x : x + px])
                else:
                    s_memory_patches.append(support_memory[:, z : z + pz, y : y + py, x : x + px])

            q_batch = torch.stack(q_patches, dim=0)
            q_coord_batch = torch.stack(q_coord_patches, dim=0) if q_coord_patches else None
            with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                if lowmem_support:
                    s_batch = torch.stack(s_patches, dim=0)
                    s_mask_batch = torch.stack(s_mask_patches, dim=0)
                    s_coord_batch = torch.stack(s_coord_patches, dim=0) if s_coord_patches else None
                    decoded_batch = backbone.match(
                        q_batch,
                        s_batch,
                        s_mask_batch,
                        q_coord=q_coord_batch,
                        s_coord=s_coord_batch,
                    )
                else:
                    s_memory_batch = torch.stack(s_memory_patches, dim=0)
                    q_emb = backbone.encode_query(q_batch)
                    decoded_batch = backbone.decode_with_support_memory(q_emb, s_memory_batch, q_coord=q_coord_batch)

            if not torch.isfinite(decoded_batch).all():
                raise FloatingPointError(
                    "Decoded feature volume contains NaN/Inf during stage3 matching. "
                    "Disable decode AMP for this step (set runtime.decode_amp=false)."
                )
            for b, (z, y, x) in enumerate(batch_coords):
                decoded_acc[:, z : z + pz, y : y + py, x : x + px] += decoded_batch[b].float()
                count_map[:, z : z + pz, y : y + py, x : x + px] += 1.0

    return (decoded_acc / count_map.clamp_min(1.0)).cpu()


def refine_decoded_volume(
    refiner: SuperResRefinementModule,
    decoded_feat: torch.Tensor,
    query_img: torch.Tensor,
    patch_size_hr: int | tuple[int, int, int] | list[int],
    stride_hr: int | tuple[int, int, int] | list[int],
    num_classes: int,
    device: torch.device,
    amp: bool = True,
    cpu_accumulate: bool = False,
    sw_batch_size: int = 1,
) -> torch.Tensor:
    refiner.eval()
    img = query_img.to(device, non_blocking=True)
    feat = decoded_feat
    _, d_hr, h_hr, w_hr = img.shape
    patch_d, patch_h, patch_w = _as_3tuple(patch_size_hr, "patch_size_hr")
    stride_d, stride_h, stride_w = _as_3tuple(stride_hr, "stride_hr")
    if patch_h % 4 != 0 or patch_w % 4 != 0:
        raise ValueError("High-resolution patch height/width must be divisible by 4.")
    z_positions = _sliding_positions(d_hr, patch_d, stride_d)
    y_positions = _sliding_positions(h_hr, patch_h, stride_h)
    x_positions = _sliding_positions(w_hr, patch_w, stride_w)

    if cpu_accumulate:
        logits_acc = torch.zeros((num_classes, d_hr, h_hr, w_hr), dtype=torch.float32)
        count_map = torch.zeros((1, d_hr, h_hr, w_hr), dtype=torch.float32)
    else:
        logits_acc = torch.zeros((num_classes, d_hr, h_hr, w_hr), device=device, dtype=torch.float32)
        count_map = torch.zeros((1, d_hr, h_hr, w_hr), device=device, dtype=torch.float32)
    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16

    coords = [(z, y, x) for z in z_positions for y in y_positions for x in x_positions]
    batch_size = max(1, int(sw_batch_size))
    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            img_patches = []
            feat_patches = []
            for z, y, x in batch_coords:
                img_patches.append(img[:, z : z + patch_d, y : y + patch_h, x : x + patch_w])
                feat_patches.append(
                    feat[
                        :,
                        z : z + patch_d,
                        y // 4 : y // 4 + patch_h // 4,
                        x // 4 : x // 4 + patch_w // 4,
                    ]
                )
            img_batch = torch.stack(img_patches, dim=0)
            feat_batch = torch.stack(feat_patches, dim=0).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                probs_batch = torch.softmax(refiner(feat_batch, img_batch), dim=1)
            if cpu_accumulate:
                probs_batch = probs_batch.float().cpu()
            else:
                probs_batch = probs_batch.float()

            for b, (z, y, x) in enumerate(batch_coords):
                if cpu_accumulate:
                    logits_acc[:, z : z + patch_d, y : y + patch_h, x : x + patch_w] += probs_batch[b]
                    count_map[:, z : z + patch_d, y : y + patch_h, x : x + patch_w] += 1.0
                else:
                    logits_acc[:, z : z + patch_d, y : y + patch_h, x : x + patch_w] += probs_batch[b]
                    count_map[:, z : z + patch_d, y : y + patch_h, x : x + patch_w] += 1.0

    return (logits_acc / count_map.clamp_min(1.0)).cpu()


def run_stage3_inference(config: dict) -> dict[str, Path]:
    device = torch.device(config["runtime"]["device"])
    out_dir = ensure_dir(config["paths"]["save_dir"])
    backbone, refiner, mapping, atlas_name = load_backbone_and_refiner(config, device)

    support = load_subject_volume(
        subject_id=config["inference"]["support_id"],
        feature_dir=config["paths"]["feature_dir"],
        data_dir=config["paths"]["data_dir"],
        image_name=config["data"]["image_name"],
        img_size=config["data"]["img_size"],
        mapping=mapping,
        mask_name=config["data"]["atlas_name"] + ".nii.gz" if config["inference"].get("support_mask_name") is None else config["inference"]["support_mask_name"],
    )
    query = load_subject_volume(
        subject_id=config["inference"]["query_id"],
        feature_dir=config["paths"]["feature_dir"],
        data_dir=config["paths"]["data_dir"],
        image_name=config["data"]["image_name"],
        img_size=config["data"]["img_size"],
        mapping=mapping,
        mask_name=config["inference"].get("query_mask_name"),
    )

    decoded_path = config["paths"].get("decoded_path")
    if decoded_path:
        decoded_arr = np.load(decoded_path, mmap_mode="r")
        decoded_feat = torch.from_numpy(np.array(decoded_arr, dtype=np.float32, copy=True))
        if not torch.isfinite(decoded_feat).all():
            raise FloatingPointError(f"Cached decoded feature volume is not finite: {decoded_path}")
    else:
        decoded_feat = compute_decoded_feature_volume(
            backbone=backbone,
            query_feat=query.feat,
            support_feat=support.feat,
            support_mask=support.mask,
            patch_size=tuple(config["runtime"]["lowres_patch_size"]),
            stride=tuple(config["runtime"]["lowres_stride"]),
            device=device,
            amp=bool(config["runtime"].get("decode_amp", False)),
            lowmem_support=config["runtime"].get("lowmem_support", True),
            sw_batch_size=int(config["runtime"].get("lowres_sw_batch_size", 1)),
            query_coord=query.coord,
            support_coord=support.coord,
        )

    logits = refine_decoded_volume(
        refiner=refiner,
        decoded_feat=decoded_feat,
        query_img=query.img,
        patch_size_hr=config["runtime"]["highres_patch_size"],
        stride_hr=config["runtime"]["highres_stride"],
        num_classes=len(mapping),
        device=device,
        amp=config["runtime"].get("amp", True),
        cpu_accumulate=bool(config["runtime"].get("cpu_accumulate_logits", device.type == "cuda")),
        sw_batch_size=int(config["runtime"].get("highres_sw_batch_size", 1)),
    )

    pred_indices = torch.argmax(logits, dim=0).numpy().astype(np.int32)
    inverse_mapping = {mapped: raw for raw, mapped in mapping.items()}
    pred_raw = np.zeros_like(pred_indices, dtype=np.int16)
    for mapped, raw in inverse_mapping.items():
        pred_raw[pred_indices == mapped] = raw

    aligned_brain_mask = None
    brain_mask_name = config["inference"].get("query_brain_mask_name", "brainmask_fs.nii.gz")
    if brain_mask_name:
        brain_mask_path = Path(config["paths"]["data_dir"]) / str(config["inference"]["query_id"]) / "T1w" / brain_mask_name
        if brain_mask_path.exists():
            raw_brain_mask = load_nii_data(brain_mask_path, dtype=np.int16)
            aligned_brain_mask = process_geometry(raw_brain_mask, (config["data"]["img_size"], config["data"]["img_size"]), is_mask=True)
    if aligned_brain_mask is None and bool(config["inference"].get("auto_brainmask_from_image", True)):
        aligned_brain_mask = query.image_brain_mask.numpy()
    if aligned_brain_mask is not None:
        pred_raw[aligned_brain_mask == 0] = 0

    pred_path = out_dir / f"pred_{config['inference']['query_id']}_{atlas_name}.nii.gz"
    nib.save(nib.Nifti1Image(pred_raw.transpose(1, 2, 0), query.affine), pred_path)

    outputs = {"prediction": pred_path}
    if query.mask is not None:
        gt_indices = query.mask.numpy().astype(np.int32)
        gt_raw = np.zeros_like(gt_indices, dtype=np.int16)
        for mapped, raw in inverse_mapping.items():
            gt_raw[gt_indices == mapped] = raw
        gt_path = out_dir / f"gt_{config['inference']['query_id']}_{atlas_name}.nii.gz"
        nib.save(nib.Nifti1Image(gt_raw.transpose(1, 2, 0), query.affine), gt_path)
        outputs["ground_truth"] = gt_path
    return outputs
