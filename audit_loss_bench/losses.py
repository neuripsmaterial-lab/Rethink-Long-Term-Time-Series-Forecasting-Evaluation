from __future__ import annotations

import torch
import torch.nn.functional as F


def _corr_component(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_centered = pred - pred.mean(dim=-1, keepdim=True)
    target_centered = target - target.mean(dim=-1, keepdim=True)
    numerator = (pred_centered * target_centered).sum(dim=-1)
    denominator = torch.sqrt((pred_centered.square().sum(dim=-1) + 1e-8) * (target_centered.square().sum(dim=-1) + 1e-8))
    corr = numerator / denominator
    return 1.0 - corr.mean()


def first_diff_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-1] < 2:
        return F.l1_loss(pred, target)
    return F.l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1]) + 0.25 * F.l1_loss(pred, target)


def hybrid_balanced(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * F.mse_loss(pred, target) + 0.25 * F.l1_loss(pred, target) + 0.25 * _corr_component(pred, target)


def hybrid_extreme_sensitive(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cutoff = torch.quantile(target.detach(), 0.8)
    weights = torch.where(target >= cutoff, torch.tensor(2.5, device=target.device), torch.tensor(1.0, device=target.device))
    weighted_mae = (weights * (pred - target).abs()).mean()
    return 0.4 * F.mse_loss(pred, target) + 0.6 * weighted_mae


def get_loss(name: str):
    key = name.lower()
    if key == "mse":
        return F.mse_loss
    if key == "mae":
        return F.l1_loss
    if key == "huber":
        return lambda pred, target: F.huber_loss(pred, target, delta=1.0)
    if key == "first_diff_mae":
        return first_diff_mae
    if key == "hybrid_balanced":
        return hybrid_balanced
    if key == "hybrid_extreme_sensitive":
        return hybrid_extreme_sensitive
    raise ValueError(f"Unsupported loss: {name}")
