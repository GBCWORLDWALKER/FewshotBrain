from __future__ import annotations

import random
from typing import Literal, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

SliceAxis = Literal["axial", "coronal", "sagittal"]


def load_mri_volume(path: str) -> np.ndarray:
    image = nib.load(path)
    return np.ascontiguousarray(image.get_fdata(dtype=np.float32))


def load_segmentation_volume(path: str) -> np.ndarray:
    image = nib.load(path)
    return np.ascontiguousarray(np.asanyarray(image.dataobj))


class MRISelfSupervisedDataset(Dataset):
    def __init__(
        self,
        volume_paths: Sequence[str],
        seg_paths_dict: Optional[dict[str, Sequence[str]]] = None,
        label_mappings: Optional[dict[str, dict[int, int]]] = None,
        axis: SliceAxis = "axial",
        mae_mask_ratio: float = 0.75,
        mae_patch_size: int = 16,
        intensity_norm: Literal["zscore", "minmax", "none"] = "zscore",
        clip_percentiles: Optional[tuple[float, float]] = (1.0, 99.0),
        resize: tuple[int, int] = (192, 192),
        cache_volumes: bool = True,
        remove_black: bool = True,
        edge_mode: Literal["replicate", "reflect", "skip"] = "reflect",
        recon_target_mode: Literal["neighbors", "center"] = "neighbors",
        transform=None,
        seed: int = 0,
        bg_threshold: float = 0.0,
        precomputed_vol_stats: Optional[Sequence[dict[str, float]]] = None,
        precomputed_vol_bboxes: Optional[Sequence[tuple[int, int, int, int, int, int]]] = None,
    ) -> None:
        if not volume_paths:
            raise ValueError("volume_paths must not be empty")
        self.paths = list(volume_paths)
        self.seg_paths_dict = seg_paths_dict or {}
        self.atlas_keys = list(self.seg_paths_dict.keys())
        self.axis = axis
        self.mae_mask_ratio = mae_mask_ratio
        self.mae_patch_size = mae_patch_size
        self.intensity_norm = intensity_norm
        self.clip = clip_percentiles
        self.resize = resize
        self.cache_volumes = cache_volumes
        self.remove_black = remove_black
        self.edge_mode = edge_mode
        self.recon_target_mode = recon_target_mode
        self.transform = transform
        self.rng = random.Random(seed)
        self.bg_threshold = bg_threshold

        if self.resize[0] % self.mae_patch_size != 0 or self.resize[1] % self.mae_patch_size != 0:
            raise ValueError(f"Resize {self.resize} must be divisible by patch size {self.mae_patch_size}")

        self._vols = [load_mri_volume(path) for path in self.paths] if cache_volumes else [None] * len(self.paths)
        self._imgs = [None] * len(self.paths) if cache_volumes else [nib.load(path) for path in self.paths]
        self.volume_shapes = [
            tuple(vol.shape[:3]) if cache_volumes else tuple(img.shape[:3])
            for vol, img in zip(self._vols, self._imgs)
        ]

        self._seg_vols: dict[str, list[Optional[np.ndarray]]] = {}
        for atlas_key, atlas_paths in self.seg_paths_dict.items():
            if len(atlas_paths) != len(self.paths):
                raise ValueError(f"Atlas {atlas_key} path count does not match MRI count")
            if cache_volumes:
                self._seg_vols[atlas_key] = [load_segmentation_volume(path) for path in atlas_paths]
            else:
                self._seg_vols[atlas_key] = [None] * len(atlas_paths)

        self.luts: dict[str, np.ndarray] = {}
        if label_mappings:
            for atlas_name, mapping in label_mappings.items():
                if not mapping:
                    continue
                lut = np.full(max(mapping.keys()) + 1, -1, dtype=np.int64)
                for raw_label, mapped_label in mapping.items():
                    lut[raw_label] = mapped_label
                self.luts[atlas_name] = lut

        if precomputed_vol_stats is not None and precomputed_vol_bboxes is not None:
            self.vol_stats = list(precomputed_vol_stats)
            self.vol_bboxes = list(precomputed_vol_bboxes)
        else:
            stats_and_bboxes = [self._compute_volume_stats_and_bbox(vid) for vid in range(len(self.paths))]
            self.vol_stats = [item[0] for item in stats_and_bboxes]
            self.vol_bboxes = [item[1] for item in stats_and_bboxes]
        self.valid_slices: list[Optional[list[int]]] = [None] * len(self.paths)
        self.index: list[tuple[int, int]] = []
        self._build_index()
        self.rng.shuffle(self.index)
        if not self.index:
            raise RuntimeError("No valid slices found after filtering")

    def __len__(self) -> int:
        return len(self.index)

    def _get_vol(self, vid: int) -> np.ndarray:
        if self.cache_volumes:
            return self._vols[vid]
        return np.ascontiguousarray(self._imgs[vid].get_fdata(dtype=np.float32))

    def _get_seg_vol(self, atlas_key: str, vid: int) -> np.ndarray:
        cached = self._seg_vols[atlas_key][vid]
        if cached is not None:
            return cached
        loaded = load_segmentation_volume(self.seg_paths_dict[atlas_key][vid])
        if self.cache_volumes:
            self._seg_vols[atlas_key][vid] = loaded
        return loaded

    def _compute_volume_stats(self, vid: int) -> dict[str, float]:
        vol = self._get_vol(vid)
        vals = vol[np.abs(vol) > self.bg_threshold]
        if vals.size == 0:
            vals = vol.ravel()
        if self.clip is not None:
            lo, hi = np.percentile(vals, [self.clip[0], self.clip[1]])
            vals_clipped = np.clip(vals, lo, hi) if hi > lo else vals
        else:
            lo, hi = None, None
            vals_clipped = vals
        return {
            "clip_low": float(lo) if lo is not None else None,
            "clip_high": float(hi) if hi is not None else None,
            "mean": float(vals_clipped.mean()) if vals_clipped.size > 0 else 0.0,
            "std": float(vals_clipped.std()) if vals_clipped.size > 0 else 1.0,
            "min": float(vals_clipped.min()) if vals_clipped.size > 0 else float(vals.min()),
            "max": float(vals_clipped.max()) if vals_clipped.size > 0 else float(vals.max()),
        }

    def _compute_bbox(self, vid: int) -> tuple[int, int, int, int, int, int]:
        vol = self._get_vol(vid)
        h, w, d = vol.shape
        mask = np.abs(vol) > self.bg_threshold
        if not mask.any():
            return (0, h, 0, w, 0, d)
        h_idx = np.where(mask.any(axis=(1, 2)))[0]
        w_idx = np.where(mask.any(axis=(0, 2)))[0]
        d_idx = np.where(mask.any(axis=(0, 1)))[0]
        return (int(h_idx.min()), int(h_idx.max()) + 1, int(w_idx.min()), int(w_idx.max()) + 1, int(d_idx.min()), int(d_idx.max()) + 1)

    def _compute_volume_stats_and_bbox(self, vid: int) -> tuple[dict[str, float], tuple[int, int, int, int, int, int]]:
        vol = self._get_vol(vid)
        vals = vol[np.abs(vol) > self.bg_threshold]
        if vals.size == 0:
            vals = vol.ravel()
        if self.clip is not None:
            lo, hi = np.percentile(vals, [self.clip[0], self.clip[1]])
            vals_clipped = np.clip(vals, lo, hi) if hi > lo else vals
        else:
            lo, hi = None, None
            vals_clipped = vals
        stats = {
            "clip_low": float(lo) if lo is not None else None,
            "clip_high": float(hi) if hi is not None else None,
            "mean": float(vals_clipped.mean()) if vals_clipped.size > 0 else 0.0,
            "std": float(vals_clipped.std()) if vals_clipped.size > 0 else 1.0,
            "min": float(vals_clipped.min()) if vals_clipped.size > 0 else float(vals.min()),
            "max": float(vals_clipped.max()) if vals_clipped.size > 0 else float(vals.max()),
        }

        h, w, d = vol.shape
        mask = np.abs(vol) > self.bg_threshold
        if not mask.any():
            bbox = (0, h, 0, w, 0, d)
        else:
            h_idx = np.where(mask.any(axis=(1, 2)))[0]
            w_idx = np.where(mask.any(axis=(0, 2)))[0]
            d_idx = np.where(mask.any(axis=(0, 1)))[0]
            bbox = (
                int(h_idx.min()),
                int(h_idx.max()) + 1,
                int(w_idx.min()),
                int(w_idx.max()) + 1,
                int(d_idx.min()),
                int(d_idx.max()) + 1,
            )
        return stats, bbox

    def _axis_size(self, vol: np.ndarray) -> int:
        h, w, d = vol.shape
        if self.axis == "axial":
            return d
        if self.axis == "coronal":
            return w
        return h

    def _take_slice(self, vol: np.ndarray, sidx: int) -> np.ndarray:
        if self.axis == "axial":
            return np.asarray(vol[..., sidx])
        if self.axis == "coronal":
            return np.asarray(vol[:, sidx, :])
        return np.asarray(vol[sidx, :, :])

    def _build_index(self) -> None:
        for vid in range(len(self.paths)):
            h, w, d = self.volume_shapes[vid]
            if self.axis == "axial":
                n_slices = d
            elif self.axis == "coronal":
                n_slices = w
            else:
                n_slices = h
            if self.remove_black:
                h0, h1, w0, w1, d0, d1 = self.vol_bboxes[vid]
                if self.axis == "axial":
                    valid = list(range(max(0, d0), min(n_slices, d1)))
                elif self.axis == "coronal":
                    valid = list(range(max(0, w0), min(n_slices, w1)))
                else:
                    valid = list(range(max(0, h0), min(n_slices, h1)))
            else:
                valid = list(range(n_slices))
            if not valid:
                continue
            self.valid_slices[vid] = valid
            self.index.extend((vid, sidx) for sidx in valid)

    def _neighbors(self, vid: int, sidx: int) -> list[int]:
        valid = self.valid_slices[vid]
        pos = valid.index(sidx)
        neighbors = []
        for offset in range(-3, 4):
            target = min(max(pos + offset, 0), len(valid) - 1)
            neighbors.append(valid[target])
        return neighbors

    def _normalize(self, sl: np.ndarray, vid: int) -> np.ndarray:
        x = sl.astype(np.float32, copy=False)
        stats = self.vol_stats[vid]
        if self.clip is not None and stats["clip_low"] is not None:
            lo, hi = stats["clip_low"], stats["clip_high"]
            if hi > lo:
                x = np.clip(x, lo, hi)
        if self.intensity_norm == "zscore":
            x = (x - stats["mean"]) / (stats["std"] + 1e-6)
            x = np.clip(x, -5, 5)
        elif self.intensity_norm == "minmax":
            if stats["max"] > stats["min"]:
                x = (x - stats["min"]) / (stats["max"] - stats["min"] + 1e-6)
        return x

    def _pad_mode(self, is_mask: bool) -> tuple[str, dict]:
        if is_mask:
            return "constant", {"constant_values": 0}
        if self.edge_mode == "reflect":
            return "reflect", {}
        if self.edge_mode == "replicate":
            return "edge", {}
        return "constant", {"constant_values": 0.0}

    def _process_resize(self, arr: np.ndarray, is_mask: bool = False, return_numpy: bool = False):
        arr = np.asarray(arr)
        target_h, target_w = self.resize
        cur_h, cur_w = arr.shape
        pad_mode, pad_kwargs = self._pad_mode(is_mask)

        if cur_h > target_h:
            start_h = (cur_h - target_h) // 2
            arr = arr[start_h : start_h + target_h, :]
        if cur_w > target_w:
            start_w = (cur_w - target_w) // 2
            arr = arr[:, start_w : start_w + target_w]

        cur_h, cur_w = arr.shape
        pad_top = max(0, (target_h - cur_h) // 2)
        pad_bottom = max(0, target_h - cur_h - pad_top)
        pad_left = max(0, (target_w - cur_w) // 2)
        pad_right = max(0, target_w - cur_w - pad_left)
        if pad_top or pad_bottom or pad_left or pad_right:
            arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), mode=pad_mode, **pad_kwargs)

        if return_numpy:
            return arr.copy()
        tensor = torch.from_numpy(arr.copy())
        return tensor.long().unsqueeze(0) if is_mask else tensor.float().unsqueeze(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        vid, center = self.index[index]
        vol = self._get_vol(vid)
        h0, h1, w0, w1, d0, d1 = self.vol_bboxes[vid]

        def take_and_crop(volume_data: np.ndarray, slice_idx: int) -> np.ndarray:
            arr = self._take_slice(volume_data, slice_idx)
            if self.axis == "axial":
                return arr[h0:h1, w0:w1]
            if self.axis == "coronal":
                return arr[h0:h1, d0:d1]
            return arr[w0:w1, d0:d1]

        neighbor_indices = self._neighbors(vid, center)
        mri_slices = []
        for idx in neighbor_indices:
            raw = take_and_crop(vol, idx)
            norm = self._normalize(raw, vid)
            mri_slices.append(self._process_resize(norm, is_mask=False))
        center_slice = mri_slices[3].clone()
        if self.recon_target_mode == "neighbors":
            target = torch.cat(mri_slices, dim=0)
        elif self.recon_target_mode == "center":
            target = center_slice.clone()
        else:
            raise ValueError(f"Unknown recon_target_mode={self.recon_target_mode!r}; expected neighbors or center.")

        mask_keys = []
        mask_arrays = []
        for atlas_name in self.atlas_keys:
            seg_vol = self._get_seg_vol(atlas_name, vid)
            raw_seg = take_and_crop(seg_vol, center).astype(np.int64)
            if atlas_name in self.luts:
                lut = self.luts[atlas_name]
                mapped_seg = np.full(raw_seg.shape, -1, dtype=np.int64)
                valid = (raw_seg >= 0) & (raw_seg < len(lut))
                mapped_seg[valid] = lut[raw_seg[valid]]
                unknown = mapped_seg < 0
                if np.any(unknown):
                    unknown_labels = np.unique(raw_seg[unknown]).astype(int).tolist()
                    raise ValueError(
                        f"Atlas {atlas_name} contains raw labels not present in LUT: {unknown_labels[:20]}"
                    )
                raw_seg = mapped_seg
            mask_keys.append(atlas_name)
            mask_arrays.append(self._process_resize(raw_seg, is_mask=True, return_numpy=True))

        image_np = center_slice.permute(1, 2, 0).numpy()
        if self.transform is not None:
            augmented = self.transform(image=image_np, masks=mask_arrays)
            input_tensor = torch.from_numpy(augmented["image"]).permute(2, 0, 1)
            mask_arrays = augmented["masks"]
        else:
            input_tensor = center_slice

        seg_dict = {}
        for atlas_name, mask_np in zip(mask_keys, mask_arrays):
            tensor = torch.from_numpy(mask_np).long()
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            seg_dict[atlas_name] = tensor

        if input_tensor.shape[0] == 1:
            input_tensor = input_tensor.repeat(3, 1, 1)

        h, w = self.resize
        h_p, w_p = h // self.mae_patch_size, w // self.mae_patch_size
        num_patches = h_p * w_p
        num_masked = int(num_patches * self.mae_mask_ratio)
        mask_indices = np.random.permutation(num_patches)[:num_masked]
        mask_flat = np.zeros(num_patches, dtype=bool)
        mask_flat[mask_indices] = True
        patch_mask = mask_flat.reshape(h_p, w_p)
        mask_upscaled = torch.from_numpy(np.repeat(np.repeat(patch_mask, self.mae_patch_size, axis=0), self.mae_patch_size, axis=1))
        masked_input = input_tensor.clone()
        masked_input[:, mask_upscaled] = 0.0

        return {
            "input": masked_input.float(),
            "target": target.float(),
            "seg_labels": seg_dict,
            "mae_mask_patches": torch.from_numpy(mask_flat),
        }
