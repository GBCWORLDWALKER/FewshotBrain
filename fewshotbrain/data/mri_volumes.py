from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class VolumeSubjectRecord:
    subject_id: str
    image_path: Path
    seg_paths: dict[str, Path]


def dataset_key_from_subject(subject_id: str) -> str:
    parts = subject_id.split("-")
    if len(parts) >= 2:
        return parts[1]
    return subject_id[:3]


def find_stage1_volume_records(
    data_dir: str | Path,
    atlas_names: Sequence[str],
    atlas_filenames: dict[str, str],
    image_name: str,
    max_subjects: Optional[int] = None,
) -> list[VolumeSubjectRecord]:
    root = Path(data_dir)
    records: list[VolumeSubjectRecord] = []
    for subject_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        t1w = subject_dir / "T1w"
        image_path = t1w / image_name
        if not image_path.exists():
            continue
        seg_paths: dict[str, Path] = {}
        ok = True
        for atlas_name in atlas_names:
            mask_path = t1w / atlas_filenames[atlas_name]
            if not mask_path.exists():
                ok = False
                break
            seg_paths[atlas_name] = mask_path
        if not ok:
            continue
        records.append(VolumeSubjectRecord(subject_dir.name, image_path, seg_paths))
        if max_subjects is not None and len(records) >= max_subjects:
            break
    if not records:
        raise RuntimeError(f"No stage1 volume records found in {root}")
    return records


def build_label_mappings(
    records: Sequence[VolumeSubjectRecord],
    atlas_names: Sequence[str],
    label_scan_subjects: int,
    label_scan_subjects_per_dataset: Optional[int] = None,
) -> tuple[dict[str, dict[int, int]], dict[str, int]]:
    if label_scan_subjects_per_dataset and label_scan_subjects_per_dataset > 0:
        counts: dict[str, int] = {}
        scan_records: list[VolumeSubjectRecord] = []
        for record in records:
            key = dataset_key_from_subject(record.subject_id)
            if counts.get(key, 0) >= label_scan_subjects_per_dataset:
                continue
            scan_records.append(record)
            counts[key] = counts.get(key, 0) + 1
        scan_desc = ", ".join(f"{key}={count}" for key, count in sorted(counts.items()))
    else:
        scan_records = list(records[: min(len(records), label_scan_subjects)])
        scan_desc = str(len(scan_records))
    print(f"[stage1-volume] scanning labels for LUT: {scan_desc}", flush=True)

    mappings: dict[str, dict[int, int]] = {}
    num_classes: dict[str, int] = {}
    for atlas_name in atlas_names:
        unique_labels = {0}
        for record in scan_records:
            data = np.asanyarray(nib.load(str(record.seg_paths[atlas_name])).dataobj)
            unique_labels.update(np.unique(data).astype(int).tolist())
        labels = sorted(unique_labels)
        mappings[atlas_name] = {label: index for index, label in enumerate(labels)}
        num_classes[atlas_name] = len(labels)
    print(
        "[stage1-volume] atlas classes: "
        + ", ".join(f"{name}={num_classes[name]}" for name in atlas_names),
        flush=True,
    )
    return mappings, num_classes


def _volume_stats(volume: np.ndarray, bg_threshold: float = 0.0) -> dict[str, float]:
    vals = volume[np.abs(volume) > bg_threshold]
    if vals.size == 0:
        vals = volume.ravel()
    lo, hi = np.percentile(vals, [1.0, 99.0])
    vals_clipped = np.clip(vals, lo, hi) if hi > lo else vals
    return {
        "clip_low": float(lo),
        "clip_high": float(hi),
        "mean": float(vals_clipped.mean()),
        "std": float(vals_clipped.std()) if vals_clipped.size > 0 else 1.0,
    }


def normalize_volume(volume: np.ndarray, bg_threshold: float = 0.0) -> np.ndarray:
    x = volume.astype(np.float32, copy=False)
    stats = _volume_stats(x, bg_threshold=bg_threshold)
    if stats["clip_high"] > stats["clip_low"]:
        x = np.clip(x, stats["clip_low"], stats["clip_high"])
    x = (x - stats["mean"]) / (stats["std"] + 1e-6)
    return np.clip(x, -5.0, 5.0).astype(np.float32, copy=False)


def center_crop_pad_hw(arr: np.ndarray, target_hw: tuple[int, int], is_mask: bool = False) -> np.ndarray:
    if arr.ndim != 3:
        raise ValueError(f"Expected H x W x D volume, got {arr.shape}")
    target_h, target_w = target_hw
    cur_h, cur_w, _ = arr.shape
    if cur_h > target_h:
        start = (cur_h - target_h) // 2
        arr = arr[start : start + target_h, :, :]
    if cur_w > target_w:
        start = (cur_w - target_w) // 2
        arr = arr[:, start : start + target_w, :]
    cur_h, cur_w, _ = arr.shape
    pad_top = max(0, (target_h - cur_h) // 2)
    pad_bottom = max(0, target_h - cur_h - pad_top)
    pad_left = max(0, (target_w - cur_w) // 2)
    pad_right = max(0, target_w - cur_w - pad_left)
    if pad_top or pad_bottom or pad_left or pad_right:
        kwargs = {"mode": "constant", "constant_values": 0 if is_mask else 0.0}
        arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), **kwargs)
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))


class MRIVolumePatchDataset(Dataset):
    def __init__(
        self,
        records: Sequence[VolumeSubjectRecord],
        atlas_names: Sequence[str],
        label_mappings: dict[str, dict[int, int]],
        img_size: int = 256,
        patch_size: tuple[int, int, int] = (32, 128, 128),
        samples_per_epoch: int = 4096,
        mask_ratio: float = 0.5,
        mask_block_size: tuple[int, int, int] = (4, 16, 16),
        label_balanced_crop_prob: float = 0.5,
        cache_volumes: bool = True,
        cache_size: int = 12,
        bg_threshold: float = 0.0,
    ) -> None:
        if not records:
            raise ValueError("records must not be empty")
        self.records = list(records)
        self.atlas_names = list(atlas_names)
        self.img_size = int(img_size)
        self.patch_d, self.patch_h, self.patch_w = [int(v) for v in patch_size]
        self.samples_per_epoch = int(samples_per_epoch)
        self.mask_ratio = float(mask_ratio)
        self.mask_block_d, self.mask_block_h, self.mask_block_w = [int(v) for v in mask_block_size]
        self.label_balanced_crop_prob = float(label_balanced_crop_prob)
        self.cache_volumes = bool(cache_volumes)
        self.cache_size = max(1, int(cache_size))
        self.bg_threshold = float(bg_threshold)
        self.luts = self._build_luts(label_mappings)
        self._cache: OrderedDict[int, tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]] = OrderedDict()
        if self.cache_volumes:
            for idx in range(len(self.records)):
                if idx == 0 or (idx + 1) % 25 == 0 or idx + 1 == len(self.records):
                    print(f"[stage1-volume] caching volume {idx + 1}/{len(self.records)}", flush=True)
                self._cache[idx] = self._load_record(idx)

    @staticmethod
    def _build_luts(label_mappings: dict[str, dict[int, int]]) -> dict[str, np.ndarray]:
        luts: dict[str, np.ndarray] = {}
        for atlas_name, mapping in label_mappings.items():
            if not mapping:
                continue
            lut = np.full(max(mapping.keys()) + 1, -1, dtype=np.int16)
            for raw_label, mapped_label in mapping.items():
                lut[int(raw_label)] = int(mapped_label)
            luts[atlas_name] = lut
        return luts

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_record(self, idx: int) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
        record = self.records[idx]
        raw_img = np.asanyarray(nib.load(str(record.image_path)).dataobj).astype(np.float32, copy=False)
        brain = center_crop_pad_hw((raw_img > self.bg_threshold).astype(np.uint8), (self.img_size, self.img_size), is_mask=True)
        image = center_crop_pad_hw(normalize_volume(raw_img, bg_threshold=self.bg_threshold), (self.img_size, self.img_size), is_mask=False)
        image = image.astype(np.float16, copy=False)

        masks: dict[str, np.ndarray] = {}
        for atlas_name in self.atlas_names:
            raw_mask = np.asanyarray(nib.load(str(record.seg_paths[atlas_name])).dataobj).astype(np.int64, copy=False)
            mask = center_crop_pad_hw(raw_mask, (self.img_size, self.img_size), is_mask=True)
            lut = self.luts.get(atlas_name)
            if lut is not None:
                mapped = np.full(mask.shape, -1, dtype=np.int64)
                valid = (mask >= 0) & (mask < len(lut))
                mapped[valid] = lut[mask[valid]]
                unknown = mapped < 0
                if np.any(unknown):
                    unknown_labels = np.unique(mask[unknown]).astype(int).tolist()
                    raise ValueError(
                        f"Atlas {atlas_name} contains raw labels not present in LUT: {unknown_labels[:20]}"
                    )
                mask = mapped
            masks[atlas_name] = mask.astype(np.int16, copy=False)

        coords = np.argwhere(brain > 0)
        if coords.size == 0:
            depth, height, width = image.shape
            coords = np.array([[depth // 2, height // 2, width // 2]], dtype=np.int16)
        elif coords.shape[0] > 20000:
            keep = np.random.choice(coords.shape[0], size=20000, replace=False)
            coords = coords[keep]
        return image, masks, brain, coords.astype(np.int16, copy=False)

    def _get_record(self, idx: int) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if idx in self._cache:
            item = self._cache.pop(idx)
            self._cache[idx] = item
            return item
        item = self._load_record(idx)
        self._cache[idx] = item
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return item

    @staticmethod
    def _clamp_start(center: int, patch: int, max_size: int) -> int:
        start = center - random.randint(0, max(0, patch - 1))
        return min(max(0, start), max(0, max_size - patch))

    def _choose_start(self, image: np.ndarray, brain_coords: np.ndarray) -> tuple[int, int, int]:
        depth, height, width = image.shape
        if random.random() < self.label_balanced_crop_prob and len(brain_coords) > 0:
            center = brain_coords[random.randrange(len(brain_coords))].astype(int).tolist()
            return (
                self._clamp_start(center[0], self.patch_d, depth),
                self._clamp_start(center[1], self.patch_h, height),
                self._clamp_start(center[2], self.patch_w, width),
            )
        return (
            random.randint(0, max(0, depth - self.patch_d)),
            random.randint(0, max(0, height - self.patch_h)),
            random.randint(0, max(0, width - self.patch_w)),
        )

    def _masked_input(self, crop: np.ndarray) -> np.ndarray:
        if self.mask_ratio <= 0:
            return crop.copy()
        _, depth, height, width = crop.shape
        gd = max(1, int(np.ceil(depth / self.mask_block_d)))
        gh = max(1, int(np.ceil(height / self.mask_block_h)))
        gw = max(1, int(np.ceil(width / self.mask_block_w)))
        grid = np.random.rand(gd, gh, gw) < self.mask_ratio
        mask = np.repeat(np.repeat(np.repeat(grid, self.mask_block_d, axis=0), self.mask_block_h, axis=1), self.mask_block_w, axis=2)
        mask = mask[:depth, :height, :width]
        out = crop.copy()
        out[:, mask] = 0.0
        return out

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        record_idx = random.randrange(len(self.records))
        image, masks, _, brain_coords = self._get_record(record_idx)
        z, y, x = self._choose_start(image, brain_coords)
        image_crop = image[z : z + self.patch_d, y : y + self.patch_h, x : x + self.patch_w].astype(np.float32, copy=False)
        target = image_crop[None, ...]
        masked = self._masked_input(target)
        seg_dict = {
            atlas_name: torch.from_numpy(
                masks[atlas_name][z : z + self.patch_d, y : y + self.patch_h, x : x + self.patch_w].copy()
            ).long()
            for atlas_name in self.atlas_names
        }
        return {
            "input": torch.from_numpy(masked.copy()).float(),
            "target": torch.from_numpy(target.copy()).float(),
            "seg_labels": seg_dict,
        }
