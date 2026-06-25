from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        bg_weight: float = 0.25,
        reduction: str = "mean",
        class_balanced: bool = False,
        class_weight_power: float = 0.5,
        class_weight_max: float = 8.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.bg_weight = bg_weight
        self.reduction = reduction
        self.class_balanced = class_balanced
        self.class_weight_power = class_weight_power
        self.class_weight_max = class_weight_max

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        target_flat = target.view(-1)
        alpha = torch.ones(num_classes, device=logits.device)
        alpha[0] = self.bg_weight
        log_pt = F.log_softmax(logits, dim=1)
        logpt = log_pt.gather(1, target.unsqueeze(1)).view(-1)
        pt = logpt.exp()
        loss = -((1 - pt) ** self.gamma) * logpt
        loss = loss * alpha[target_flat]
        if self.class_balanced:
            counts = torch.bincount(target_flat, minlength=num_classes).float()
            present = counts > 0
            class_weights = counts.clamp_min(1.0).pow(-self.class_weight_power)
            class_weights = class_weights * present.float()
            voxel_weights = class_weights[target_flat]
            class_weights = class_weights / voxel_weights[voxel_weights > 0].mean().clamp_min(1e-6)
            class_weights = class_weights.clamp(max=self.class_weight_max) * present.float()
            voxel_weights = class_weights[target_flat]
            loss = loss * voxel_weights
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


class DiceFocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        bg_weight: float = 0.25,
        include_background: bool = False,
        class_balanced_focal: bool = False,
        focal_class_weight_power: float = 0.5,
        focal_class_weight_max: float = 8.0,
        dice_class_weight_power: float = 0.0,
        dice_class_weight_max: float = 8.0,
        boundary_weight: float = 0.0,
        boundary_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.focal = FocalLoss(
            gamma=gamma,
            bg_weight=bg_weight,
            class_balanced=class_balanced_focal,
            class_weight_power=focal_class_weight_power,
            class_weight_max=focal_class_weight_max,
        )
        self.include_background = include_background
        self.dice_class_weight_power = dice_class_weight_power
        self.dice_class_weight_max = dice_class_weight_max
        self.boundary_weight = boundary_weight
        self.boundary_kernel_size = max(3, int(boundary_kernel_size) | 1)

    def _boundary_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.boundary_weight <= 0:
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        kernel = self.boundary_kernel_size
        padding = kernel // 2
        target_float = target.unsqueeze(1).float()
        local_max = F.max_pool3d(target_float, kernel_size=kernel, stride=1, padding=padding)
        local_min = -F.max_pool3d(-target_float, kernel_size=kernel, stride=1, padding=padding)
        boundary = (local_max != local_min).squeeze(1).float()
        boundary_voxels = boundary.sum()
        if boundary_voxels <= 0:
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        log_pt = F.log_softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        return (-(log_pt) * boundary).sum() / boundary_voxels

    def forward(self, logits: torch.Tensor, target: torch.Tensor, focal_weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        focal_loss = self.focal(logits, target)
        num_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        target_onehot = F.one_hot(target, num_classes=num_classes).movedim(-1, 1).float()
        dims = tuple(range(2, target_onehot.ndim))
        intersection = torch.sum(probs * target_onehot, dim=dims)
        cardinality = torch.sum(probs + target_onehot, dim=dims)
        dice_score = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)

        target_sums = torch.sum(target_onehot, dim=dims)
        mask = (target_sums > 0).float()
        start_class = 0 if self.include_background else 1
        dice_score_sel = dice_score[:, start_class:]
        mask_sel = mask[:, start_class:]
        if self.dice_class_weight_power > 0:
            target_sums_sel = target_sums[:, start_class:]
            dice_weights = target_sums_sel.clamp_min(1.0).pow(-self.dice_class_weight_power)
            dice_weights = dice_weights * mask_sel
            present_weights = dice_weights[mask_sel > 0]
            if present_weights.numel() > 0:
                dice_weights = dice_weights / present_weights.mean().clamp_min(1e-6)
                dice_weights = dice_weights.clamp(max=self.dice_class_weight_max) * mask_sel
            denom = torch.sum(dice_weights)
            dice_loss = (
                1.0 - torch.sum(dice_score_sel * dice_weights) / denom
                if denom > 0
                else torch.tensor(0.0, device=logits.device)
            )
        else:
            num_valid = torch.sum(mask_sel)
            dice_loss = (
                1.0 - torch.sum(dice_score_sel * mask_sel) / num_valid
                if num_valid > 0
                else torch.tensor(0.0, device=logits.device)
            )
        boundary_loss = self._boundary_loss(logits, target)

        total_loss = focal_weight * focal_loss + dice_loss + self.boundary_weight * boundary_loss
        return total_loss, focal_loss, dice_loss


def compute_macro_dice_from_labels(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    dice_scores = []
    for cls in range(1, num_classes):
        pred_mask = pred == cls
        target_mask = target == cls
        union = pred_mask.sum().item() + target_mask.sum().item()
        if union == 0:
            continue
        inter = (pred_mask & target_mask).sum().item()
        dice_scores.append((2.0 * inter) / (union + 1e-5))
    return float(sum(dice_scores) / len(dice_scores)) if dice_scores else 1.0


def outside_brain_foreground_penalty(logits: torch.Tensor, brain_mask: torch.Tensor) -> torch.Tensor:
    """Penalize foreground probability outside the brain region."""
    if brain_mask.ndim == logits.ndim:
        brain_mask = brain_mask.squeeze(1)
    brain_mask = brain_mask.long()
    outside = (brain_mask == 0).float()
    outside_voxels = outside.sum()
    if outside_voxels <= 0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    probs = torch.softmax(logits, dim=1)
    bg_prob = probs[:, 0]
    outside_fg_prob = (1.0 - bg_prob) * outside
    return outside_fg_prob.sum() / outside_voxels
