from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


def load_nii_data(path: str | Path, dtype=np.float32) -> np.ndarray:
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"Missing NIfTI file: {image_path}")
    image = nib.load(str(image_path))
    return np.asanyarray(image.dataobj).astype(dtype)


def process_geometry(arr: np.ndarray, target_hw: tuple[int, int], is_mask: bool = False) -> np.ndarray:
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {arr.shape}")

    h_in, w_in, _ = arr.shape
    target_h, target_w = target_hw

    if h_in > target_h:
        start_h = (h_in - target_h) // 2
        arr = arr[start_h : start_h + target_h, :, :]
    if w_in > target_w:
        start_w = (w_in - target_w) // 2
        arr = arr[:, start_w : start_w + target_w, :]

    h_cur, w_cur, _ = arr.shape
    pad_top = max(0, (target_h - h_cur) // 2)
    pad_bottom = max(0, target_h - h_cur - pad_top)
    pad_left = max(0, (target_w - w_cur) // 2)
    pad_right = max(0, target_w - w_cur - pad_left)

    if pad_top or pad_bottom or pad_left or pad_right:
        fill = 0 if is_mask else 0.0
        arr = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=fill,
        )

    return np.transpose(arr, (2, 0, 1))


def normalize_image(volume: np.ndarray) -> np.ndarray:
    foreground = volume > 0
    if not foreground.any():
        return np.zeros_like(volume, dtype=np.float32)
    mean = volume[foreground].mean()
    std = volume[foreground].std() + 1e-6
    volume = (volume - mean) / std
    return np.clip(volume, -5.0, 5.0)


def _dataset_key(subject_name: str) -> str:
    return subject_name[:3]


def scan_and_build_lut(
    atlas_dir: str | Path,
    atlas_name: str,
    num_scan: int = 5,
    per_dataset_scan: int | None = None,
) -> tuple[dict[int, int], int]:
    atlas_root = Path(atlas_dir)
    all_subject_dirs = sorted([p for p in atlas_root.iterdir() if p.is_dir()])
    if per_dataset_scan and per_dataset_scan > 0:
        grouped: dict[str, list[Path]] = {}
        for subject_dir in all_subject_dirs:
            grouped.setdefault(_dataset_key(subject_dir.name), []).append(subject_dir)
        subject_dirs = []
        for key in sorted(grouped):
            subject_dirs.extend(grouped[key][:per_dataset_scan])
    else:
        subject_dirs = all_subject_dirs[:num_scan]
    unique_labels = {0}
    for subject_dir in subject_dirs:
        mask_path = subject_dir / "T1w" / f"{atlas_name}.nii.gz"
        if not mask_path.exists():
            continue
        data = np.asanyarray(nib.load(str(mask_path)).dataobj)
        unique_labels.update(np.unique(data).astype(int).tolist())
    sorted_labels = sorted(unique_labels)
    mapping = {label: index for index, label in enumerate(sorted_labels)}
    return mapping, len(sorted_labels)


@dataclass
class SubjectRecord:
    subject_id: str
    feat_path: Path
    mask_path: Path
    image_path: Path


class OneShotFeatureDataset(Dataset):
    def __init__(
        self,
        feature_dir: str | Path,
        atlas_dir: str | Path,
        atlas_name: str,
        image_name: str = "T1w_acpc_dc_restore_brain.nii.gz",
        label_mapping: Optional[dict[int, int]] = None,
        crop_size_feat: tuple[int, int, int] = (32, 32, 32),
        img_size: int = 288,
        cache_masks: bool = True,
        cache_images: bool = False,
        allowed_subject_ids: Optional[set[str]] = None,
        synthetic_label_tasks: bool = False,
        synthetic_task_prob: float = 1.0,
        synthetic_min_groups: int = 2,
        synthetic_max_groups: int = 16,
        label_balanced_crop_prob: float = 0.0,
        label_cache_max_voxels: int = 4096,
    ) -> None:
        self.feature_dir = Path(feature_dir)
        self.atlas_dir = Path(atlas_dir)
        self.atlas_name = atlas_name
        self.image_name = image_name
        self.crop_d, self.crop_h, self.crop_w = crop_size_feat
        self.img_size = img_size
        self.scale_factor = 4
        self.cache_masks = cache_masks
        self.cache_images = cache_images
        self.synthetic_label_tasks = bool(synthetic_label_tasks)
        self.synthetic_task_prob = float(synthetic_task_prob)
        self.synthetic_min_groups = max(1, int(synthetic_min_groups))
        self.synthetic_max_groups = max(self.synthetic_min_groups, int(synthetic_max_groups))
        self.label_balanced_crop_prob = float(label_balanced_crop_prob)
        self.label_cache_max_voxels = max(1, int(label_cache_max_voxels))
        self.mask_cache: dict[int, np.ndarray] = {}
        self.image_cache: dict[int, np.ndarray] = {}
        self.brain_cache: dict[int, np.ndarray] = {}
        self.coord_cache: dict[tuple[int, tuple[int, int, int]], np.ndarray] = {}
        self.label_voxel_cache: dict[tuple[int, int], np.ndarray] = {}
        self.subject_label_voxel_cache: dict[int, dict[int, np.ndarray]] = {}

        self.lut = None
        if label_mapping:
            max_raw = max(label_mapping.keys())
            self.lut = np.full(max_raw + 1, -1, dtype=np.int64)
            for raw_label, mapped_label in label_mapping.items():
                self.lut[raw_label] = mapped_label

        self.data_list: list[SubjectRecord] = []
        feat_files = sorted([p for p in self.feature_dir.iterdir() if p.suffix == ".npy"])
        for feat_path in feat_files:
            subject_id = feat_path.name.split("_")[0]
            if allowed_subject_ids and subject_id not in allowed_subject_ids:
                continue
            subject_root = self.atlas_dir / subject_id / "T1w"
            mask_path = subject_root / f"{atlas_name}.nii.gz"
            image_path = subject_root / image_name
            if mask_path.exists() and image_path.exists():
                self.data_list.append(
                    SubjectRecord(
                        subject_id=subject_id,
                        feat_path=feat_path,
                        mask_path=mask_path,
                        image_path=image_path,
                    )
                )

        if not self.data_list:
            raise RuntimeError(
                f"No valid subject pairs found for atlas={atlas_name} in feature_dir={self.feature_dir}"
            )

    def __len__(self) -> int:
        return len(self.data_list)

    def get_subject_ids(self) -> list[str]:
        return [item.subject_id for item in self.data_list]

    def _get_feat_mmap(self, idx: int) -> np.ndarray:
        return np.load(self.data_list[idx].feat_path, mmap_mode="r")

    def _get_mask(self, idx: int) -> np.ndarray:
        if self.cache_masks and idx in self.mask_cache:
            return self.mask_cache[idx]

        raw_mask = load_nii_data(self.data_list[idx].mask_path, dtype=np.int16)
        aligned_mask = process_geometry(raw_mask, (self.img_size, self.img_size), is_mask=True)
        if self.lut is not None:
            mask_copy = aligned_mask.copy()
            mapped_mask = np.full(mask_copy.shape, -1, dtype=np.int64)
            valid = (mask_copy >= 0) & (mask_copy < len(self.lut))
            mapped_mask[valid] = self.lut[mask_copy[valid]]
            unknown = mapped_mask < 0
            if np.any(unknown):
                unknown_labels = np.unique(mask_copy[unknown]).astype(int).tolist()
                raise ValueError(
                    f"Mask {self.data_list[idx].mask_path} contains raw labels not present in LUT: "
                    f"{unknown_labels[:20]}"
                )
            aligned_mask = mapped_mask
        if self.cache_masks:
            self.mask_cache[idx] = aligned_mask
        return aligned_mask

    def _get_image(self, idx: int) -> np.ndarray:
        if self.cache_images and idx in self.image_cache:
            return self.image_cache[idx]

        raw_img = load_nii_data(self.data_list[idx].image_path, dtype=np.float32)
        aligned_img = process_geometry(raw_img, (self.img_size, self.img_size), is_mask=False)
        self.brain_cache[idx] = (aligned_img > 0).astype(np.uint8)
        normalized = normalize_image(aligned_img)
        if self.cache_images:
            self.image_cache[idx] = normalized
        return normalized

    def _get_brain_mask(self, idx: int) -> np.ndarray:
        if idx in self.brain_cache:
            return self.brain_cache[idx]
        raw_img = load_nii_data(self.data_list[idx].image_path, dtype=np.float32)
        aligned_img = process_geometry(raw_img, (self.img_size, self.img_size), is_mask=False)
        brain_mask = (aligned_img > 0).astype(np.uint8)
        self.brain_cache[idx] = brain_mask
        return brain_mask

    def _get_bbox_coord(self, idx: int, feat_shape: tuple[int, int, int]) -> np.ndarray:
        """Return feature-grid x/y/z coordinates normalized inside the subject brain bbox."""
        cache_key = (idx, tuple(int(v) for v in feat_shape))
        if cache_key in self.coord_cache:
            return self.coord_cache[cache_key]

        depth, feat_h, feat_w = (int(v) for v in feat_shape)
        brain = self._get_brain_mask(idx)
        coords = np.argwhere(brain > 0)
        if coords.size == 0:
            z_min, y_min, x_min = 0.0, 0.0, 0.0
            z_max, y_max, x_max = max(1.0, depth - 1.0), max(1.0, self.img_size - 1.0), max(1.0, self.img_size - 1.0)
        else:
            z_min, y_min, x_min = coords.min(axis=0).astype(np.float32).tolist()
            z_max, y_max, x_max = coords.max(axis=0).astype(np.float32).tolist()

        z_axis = np.arange(depth, dtype=np.float32)
        y_axis = (np.arange(feat_h, dtype=np.float32) + 0.5) * self.scale_factor - 0.5
        x_axis = (np.arange(feat_w, dtype=np.float32) + 0.5) * self.scale_factor - 0.5

        def normalize(axis: np.ndarray, lo: float, hi: float) -> np.ndarray:
            denom = max(1.0, float(hi - lo))
            return np.clip(((axis - float(lo)) / denom) * 2.0 - 1.0, -1.5, 1.5)

        z_norm = normalize(z_axis, z_min, z_max)
        y_norm = normalize(y_axis, y_min, y_max)
        x_norm = normalize(x_axis, x_min, x_max)
        zz, yy, xx = np.meshgrid(z_norm, y_norm, x_norm, indexing="ij")
        coord = np.stack([xx, yy, zz], axis=0).astype(np.float32, copy=False)
        self.coord_cache[cache_key] = coord
        return coord

    def preload_to_ram(self) -> None:
        for idx in range(len(self.data_list)):
            self.mask_cache[idx] = self._get_mask(idx)
            self.image_cache[idx] = self._get_image(idx)
            self.brain_cache[idx] = self._get_brain_mask(idx)

    def _build_subject_label_voxel_cache(self, idx: int) -> dict[int, np.ndarray]:
        if idx in self.subject_label_voxel_cache:
            return self.subject_label_voxel_cache[idx]
        mask = self._get_mask(idx)
        foreground_coords = np.argwhere(mask > 0)
        if len(foreground_coords) == 0:
            self.subject_label_voxel_cache[idx] = {}
            return self.subject_label_voxel_cache[idx]

        labels_at_coords = mask[
            foreground_coords[:, 0],
            foreground_coords[:, 1],
            foreground_coords[:, 2],
        ].astype(np.int32, copy=False)
        subject_cache: dict[int, np.ndarray] = {}
        for label in np.unique(labels_at_coords).astype(int).tolist():
            positions = np.flatnonzero(labels_at_coords == label)
            if len(positions) > self.label_cache_max_voxels:
                positions = np.random.choice(positions, size=self.label_cache_max_voxels, replace=False)
            subject_cache[label] = foreground_coords[positions].astype(np.int16, copy=False)
        self.subject_label_voxel_cache[idx] = subject_cache
        return subject_cache

    def _get_label_voxels(self, idx: int, label: int) -> np.ndarray:
        key = (idx, int(label))
        if key in self.label_voxel_cache:
            return self.label_voxel_cache[key]
        coords = self._build_subject_label_voxel_cache(idx).get(int(label))
        if coords is None:
            coords = np.empty((0, 3), dtype=np.int16)
        self.label_voxel_cache[key] = coords
        return coords

    @staticmethod
    def _clamp_start(value: int, max_start: int) -> int:
        return min(max(0, int(value)), max(0, int(max_start)))

    def _choose_label_balanced_start(
        self,
        idx_query: int,
        mask_q: np.ndarray,
        max_d: int,
        max_h: int,
        max_w: int,
    ) -> tuple[int, int, int] | None:
        if self.label_balanced_crop_prob <= 0 or random.random() >= self.label_balanced_crop_prob:
            return None
        labels = np.unique(mask_q)
        labels = labels[labels > 0]
        if labels.size == 0:
            return None

        label_choices = labels.astype(int).tolist()
        random.shuffle(label_choices)
        for label in label_choices[:8]:
            coords = self._get_label_voxels(idx_query, label)
            if len(coords) == 0:
                continue
            z, y, x = coords[random.randrange(len(coords))].astype(int).tolist()
            d_center = z
            h_center = y // self.scale_factor
            w_center = x // self.scale_factor
            d_start = d_center - random.randint(0, max(0, self.crop_d - 1))
            h_start = h_center - random.randint(0, max(0, self.crop_h - 1))
            w_start = w_center - random.randint(0, max(0, self.crop_w - 1))
            return (
                self._clamp_start(d_start, max_d),
                self._clamp_start(h_start, max_h),
                self._clamp_start(w_start, max_w),
            )
        return None

    def _apply_synthetic_label_task(
        self,
        q_mask_crop: np.ndarray,
        s_mask_crop: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.synthetic_label_tasks or random.random() >= self.synthetic_task_prob:
            return q_mask_crop, s_mask_crop

        labels = np.union1d(np.unique(q_mask_crop), np.unique(s_mask_crop))
        labels = labels[labels > 0].astype(int)
        if labels.size < 2:
            return q_mask_crop, s_mask_crop

        label_list = labels.tolist()
        random.shuffle(label_list)
        max_groups = min(self.synthetic_max_groups, len(label_list))
        min_groups = min(self.synthetic_min_groups, max_groups)
        num_groups = random.randint(min_groups, max_groups)

        max_label = max(label_list)
        lut = np.zeros(max_label + 1, dtype=np.int64)
        for pos, label in enumerate(label_list):
            group_id = (pos + 1) if pos < num_groups else random.randint(1, num_groups)
            lut[label] = group_id

        q_safe = q_mask_crop.copy()
        s_safe = s_mask_crop.copy()
        q_safe[q_safe > max_label] = 0
        s_safe[s_safe > max_label] = 0
        return lut[q_safe], lut[s_safe]

    def __getitem__(self, idx_query: int) -> dict[str, torch.Tensor]:
        if len(self.data_list) > 1:
            idx_support = idx_query
            while idx_support == idx_query:
                idx_support = random.randint(0, len(self.data_list) - 1)
        else:
            idx_support = idx_query

        feat_q = self._get_feat_mmap(idx_query)
        feat_s = self._get_feat_mmap(idx_support)
        mask_q = self._get_mask(idx_query)
        mask_s = self._get_mask(idx_support)
        img_q = self._get_image(idx_query)
        brain_q = self._get_brain_mask(idx_query)

        d_q, hf, wf, _ = feat_q.shape
        d_s, _, _, _ = feat_s.shape

        max_d = min(d_q, d_s) - self.crop_d
        max_h = hf - self.crop_h
        max_w = wf - self.crop_w

        balanced_start = self._choose_label_balanced_start(idx_query, mask_q, max_d, max_h, max_w)
        if balanced_start is not None:
            d_start, h_start, w_start = balanced_start
        elif max_d > 0 and max_h > 0 and max_w > 0:
            d_start = random.randint(0, max_d)
            h_start = random.randint(0, max_h)
            w_start = random.randint(0, max_w)
        else:
            d_start, h_start, w_start = 0, 0, 0

        jitter = 4
        d_offset = random.randint(-jitter, jitter)
        h_offset = random.randint(-jitter, jitter)
        w_offset = random.randint(-jitter, jitter)

        d_support = min(max(0, d_start + d_offset), max(0, d_s - self.crop_d))
        h_support = min(max(0, h_start + h_offset), max(0, hf - self.crop_h))
        w_support = min(max(0, w_start + w_offset), max(0, wf - self.crop_w))

        q_crop = feat_q[d_start : d_start + self.crop_d, h_start : h_start + self.crop_h, w_start : w_start + self.crop_w, :]
        s_crop = feat_s[d_support : d_support + self.crop_d, h_support : h_support + self.crop_h, w_support : w_support + self.crop_w, :]
        q_coord = self._get_bbox_coord(idx_query, (d_q, hf, wf))[
            :, d_start : d_start + self.crop_d, h_start : h_start + self.crop_h, w_start : w_start + self.crop_w
        ]
        s_coord = self._get_bbox_coord(idx_support, (d_s, hf, wf))[
            :, d_support : d_support + self.crop_d, h_support : h_support + self.crop_h, w_support : w_support + self.crop_w
        ]

        q_feat_tensor = torch.from_numpy(q_crop.copy()).permute(3, 0, 1, 2).float()
        s_feat_tensor = torch.from_numpy(s_crop.copy()).permute(3, 0, 1, 2).float()

        qz, qy, qx = d_start, h_start * self.scale_factor, w_start * self.scale_factor
        sz, sy, sx = d_support, h_support * self.scale_factor, w_support * self.scale_factor
        cd, ch, cw = self.crop_d, self.crop_h * self.scale_factor, self.crop_w * self.scale_factor

        q_mask_crop = mask_q[qz : qz + cd, qy : qy + ch, qx : qx + cw]
        s_mask_crop = mask_s[sz : sz + cd, sy : sy + ch, sx : sx + cw]
        q_img_crop = img_q[qz : qz + cd, qy : qy + ch, qx : qx + cw]
        s_img = self._get_image(idx_support)
        s_img_crop = s_img[sz : sz + cd, sy : sy + ch, sx : sx + cw]
        q_brain_crop = brain_q[qz : qz + cd, qy : qy + ch, qx : qx + cw]
        q_mask_crop, s_mask_crop = self._apply_synthetic_label_task(q_mask_crop, s_mask_crop)

        return {
            "query_feat": q_feat_tensor,
            "query_img": torch.from_numpy(q_img_crop).float().unsqueeze(0),
            "query_mask": torch.from_numpy(q_mask_crop).long(),
            "query_brain_mask": torch.from_numpy(q_brain_crop).long(),
            "query_coord": torch.from_numpy(q_coord.copy()).float(),
            "support_feat": s_feat_tensor,
            "support_img": torch.from_numpy(s_img_crop).float().unsqueeze(0),
            "support_mask": torch.from_numpy(s_mask_crop).long(),
            "support_coord": torch.from_numpy(s_coord.copy()).float(),
        }


class ValidationDataset(Dataset):
    def __init__(self, feature_dataset: OneShotFeatureDataset, indices: list[int]) -> None:
        self.base_ds = feature_dataset
        self.indices = indices
        self.rng = random.Random(42)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | np.ndarray]:
        query_index = self.indices[idx]
        support_local = idx
        if len(self.indices) > 1:
            while support_local == idx:
                support_local = self.rng.randint(0, len(self.indices) - 1)
        support_index = self.indices[support_local]

        q_feat = self.base_ds._get_feat_mmap(query_index)
        q_mask = self.base_ds._get_mask(query_index)
        q_img = self.base_ds._get_image(query_index)
        q_brain = self.base_ds._get_brain_mask(query_index)
        s_feat = self.base_ds._get_feat_mmap(support_index)
        s_mask = self.base_ds._get_mask(support_index)
        q_coord = self.base_ds._get_bbox_coord(query_index, q_feat.shape[:3])
        s_coord = self.base_ds._get_bbox_coord(support_index, s_feat.shape[:3])

        return {
            "query_feat": q_feat,
            "query_img": torch.from_numpy(q_img).float().unsqueeze(0),
            "query_mask": torch.from_numpy(q_mask).long(),
            "query_brain_mask": torch.from_numpy(q_brain).long(),
            "query_coord": q_coord,
            "support_feat": s_feat,
            "support_mask": torch.from_numpy(s_mask).long(),
            "support_coord": s_coord,
        }
