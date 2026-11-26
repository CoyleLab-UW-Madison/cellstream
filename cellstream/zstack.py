"""
cellstream.zstack

Z-stack dimensionality handling, focus-weighting, and post-spectral 3D wave projections.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

VALID_Z_POLICIES = (
    "max",
    "mip",
    "mean",
    "sum",
    "percentile",
    "best_focus",
    "focus_weighted",
    "slice",
    "slab_max",
    "slab_mean",
    "keep",
)


def compute_z_focus_weights(
    tensor_5d: torch.Tensor,
    focus_channel: Optional[int] = None,
    sample_frames: int = 8,
) -> torch.Tensor:
    """
    Estimate normalized per-Z-slice focus sharpness weights for a 5D (T, Z, C, Y, X) tensor.
    Uses column-median FPN suppression followed by spatial gradient energy across sampled frames.
    """
    if tensor_5d.dim() != 5:
        raise ValueError(f"Expected 5D (T, Z, C, Y, X) tensor, got {tensor_5d.dim()}D.")

    T, Z, C, _, _ = tensor_5d.shape
    device = tensor_5d.device
    if Z == 1:
        return torch.ones((1,), dtype=torch.float32, device=device)

    n_samp = max(1, min(int(sample_frames), T))
    t_idx = torch.linspace(0, T - 1, steps=n_samp, device=device).round().long().unique()

    sub = tensor_5d.index_select(0, t_idx).float()
    if focus_channel is not None:
        sub = sub[:, :, int(focus_channel) : int(focus_channel) + 1, :, :]

    # Suppress stationary column fixed-pattern noise along Y before spatial gradients
    sub = sub - sub.median(dim=-2, keepdim=True).values

    dy = sub[..., 1:, :] - sub[..., :-1, :]
    dx = sub[..., :, 1:] - sub[..., :, :-1]
    energy = dy.square().mean(dim=(-1, -2)) + dx.square().mean(dim=(-1, -2))  # (Ts, Z, Cs)
    scores = energy.mean(dim=(0, 2)).clamp(min=0.0)  # (Z,)

    total = scores.sum()
    if float(total.item()) <= 1e-12:
        return torch.full((Z,), 1.0 / Z, dtype=torch.float32, device=device)
    return (scores / total).to(dtype=torch.float32)


def _quantile_along_z(tensor_5d: torch.Tensor, q: float) -> torch.Tensor:
    """Memory-safe Z-quantile reducing (T, Z, C, Y, X) -> (T, C, Y, X)."""
    T, _, C, _, _ = tensor_5d.shape
    t_f = tensor_5d.float()
    if t_f.numel() <= 4_000_000:
        return torch.quantile(t_f, q=q, dim=1)

    chunks = []
    for t in range(T):
        ch_slices = [torch.quantile(t_f[t, :, c], q=q, dim=0) for c in range(C)]
        chunks.append(torch.stack(ch_slices, dim=0))
    return torch.stack(chunks, dim=0)


def reduce_z_stack(
    tensor_5d: torch.Tensor,
    z_policy: str = "max",
    z_index: Optional[int] = None,
    z_range: Optional[Tuple[int, int]] = None,
    z_percentile: float = 90.0,
    focus_channel: Optional[int] = None,
    focus_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Reduce a 5D (T, Z, C, Y, X) tensor along Z according to `z_policy` into (T, C, Y, X),
    or return the 5D tensor unchanged when `z_policy='keep'`.
    """
    if tensor_5d.dim() != 5:
        raise ValueError(f"Expected 5D (T, Z, C, Y, X) tensor, got {tensor_5d.dim()}D.")

    policy = str(z_policy).lower()
    if policy not in VALID_Z_POLICIES:
        raise ValueError(f"Unknown z_policy '{z_policy}'. Valid options: {VALID_Z_POLICIES}")

    if policy == "keep":
        return tensor_5d

    _, Z, _, _, _ = tensor_5d.shape
    if Z == 1 and policy in ("max", "mip", "mean", "sum", "percentile", "best_focus", "focus_weighted", "slab_max", "slab_mean"):
        return tensor_5d.squeeze(1)

    if policy in ("max", "mip"):
        return tensor_5d.max(dim=1).values
    if policy == "mean":
        return tensor_5d.float().mean(dim=1).to(dtype=tensor_5d.dtype if tensor_5d.is_floating_point() else torch.float32)
    if policy == "sum":
        return tensor_5d.sum(dim=1)
    if policy == "percentile":
        q = max(0.0, min(1.0, float(z_percentile) / 100.0))
        return _quantile_along_z(tensor_5d, q)
    if policy == "slice":
        idx = Z // 2 if z_index is None else int(z_index)
        if not (-Z <= idx < Z):
            raise IndexError(f"z_index {idx} out of bounds for Z={Z}")
        return tensor_5d[:, idx, :, :, :]
    if policy in ("slab_max", "slab_mean"):
        z0, z1 = (0, Z) if z_range is None else (max(0, int(z_range[0])), min(Z, int(z_range[1])))
        if z1 <= z0:
            raise ValueError(f"Invalid z_range {(z0, z1)} for Z={Z}")
        slab = tensor_5d[:, z0:z1, :, :, :]
        return slab.max(dim=1).values if policy == "slab_max" else slab.float().mean(dim=1)

    # Focus-based policies
    weights = focus_weights
    if weights is None:
        weights = compute_z_focus_weights(tensor_5d, focus_channel=focus_channel)
    else:
        weights = torch.as_tensor(weights, dtype=torch.float32, device=tensor_5d.device)

    if policy == "best_focus":
        best_z = int(torch.argmax(weights).item())
        return tensor_5d[:, best_z, :, :, :]

    # focus_weighted
    w = weights.view(1, Z, 1, 1, 1)
    return (tensor_5d.float() * w).sum(dim=1)


def _is_phase_key(key: str) -> bool:
    kl = str(key).lower()
    return "phase" in kl


def _is_freq_or_index_key(key: str) -> bool:
    kl = str(key).lower()
    return any(tok in kl for tok in ("freq", "argmax", "scale"))


def _pick_weight_tensor(d: Dict[str, torch.Tensor], weight_key: str) -> Optional[torch.Tensor]:
    candidates = [
        weight_key,
        f"queried_{weight_key}",
        "queried_z_score",
        "z_score",
        "queried_amplitude",
        "amp",
        "full_amplitude",
    ]
    for k in candidates:
        if k in d and isinstance(d[k], torch.Tensor):
            return d[k]
    return None


def _stack_and_project_leaf_dict(
    dicts: Sequence[Dict[str, torch.Tensor]],
    weight_key: str,
    min_z_score: float,
    weights_override: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
    keys = [k for k in dicts[0].keys() if k != "_attrs" and isinstance(dicts[0][k], torch.Tensor)]
    if not keys:
        return {}, weights_override

    w_stack = weights_override
    if w_stack is None:
        w_list = [_pick_weight_tensor(d, weight_key) for d in dicts]
        if all(w is not None for w in w_list):
            w_raw = torch.stack([w.float() for w in w_list], dim=0)  # (Z, ...)
            w_stack = torch.clamp(w_raw - float(min_z_score), min=0.0)

    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        vals = torch.stack([d[k] for d in dicts], dim=0)  # (Z, ...)
        vals_f = vals.float()

        # Align spatial weights to vals shape when needed
        w_for_val = None
        if w_stack is not None:
            if w_stack.shape == vals_f.shape:
                w_for_val = w_stack
            elif w_stack.ndim == vals_f.ndim + 1 and w_stack.shape[0] == vals_f.shape[0] and w_stack.shape[-2:] == vals_f.shape[-2:]:
                # e.g. w_stack is (Z, C, Y, X) and vals is (Z, Y, X)
                w_for_val = w_stack.max(dim=1).values
            elif w_stack.ndim == vals_f.ndim and w_stack.shape[0] == vals_f.shape[0] and w_stack.shape[-2:] == vals_f.shape[-2:]:
                w_for_val = w_stack

        if _is_phase_key(k):
            if w_for_val is None:
                w_for_val = torch.ones_like(vals_f)
            w_sum = w_for_val.sum(dim=0, keepdim=True)
            w_safe = torch.where(w_sum > 1e-12, w_for_val / w_sum.clamp(min=1e-12), torch.full_like(w_for_val, 1.0 / vals_f.shape[0]))
            sin_sum = (w_safe * torch.sin(vals_f)).sum(dim=0)
            cos_sum = (w_safe * torch.cos(vals_f)).sum(dim=0)
            out[k] = torch.atan2(sin_sum, cos_sum)
        elif _is_freq_or_index_key(k):
            if w_for_val is not None:
                best_z = torch.argmax(w_for_val, dim=0, keepdim=True)
                out[k] = torch.gather(vals, 0, best_z).squeeze(0)
            else:
                out[k] = vals.max(dim=0).values
        else:
            # Amplitudes, z_scores, normalized amplitudes: preserve max oscillatory energy across Z
            out[k] = vals.max(dim=0).values

    return out, w_stack


def project_spectral_across_z(
    per_z_features: Union[Sequence[Dict], Dict],
    weight_key: str = "z_score",
    min_z_score: float = 0.0,
) -> Dict:
    """
    Aggregate per-Z-slice spectral feature dicts into a single 3D-wave-preserving feature dict.

    Unlike raw intensity MIP (where out-of-phase 3D waves across Z cancel out),
    post-spectral Z projection preserves maximum oscillatory amplitude/z-score, selects
    peak-SNR frequency at the best Z plane, and combines phase via circular SNR-weighted
    vector summation `atan2(sum w*sin(phi), sum w*cos(phi))`.
    """
    if isinstance(per_z_features, dict):
        # Single dict whose leaf tensors already have leading Z dimension
        Z = None
        for k, v in per_z_features.items():
            if k != "_attrs" and isinstance(v, torch.Tensor):
                Z = v.shape[0]
                break
        if Z is None:
            return dict(per_z_features)
        slices = [{k: v[z] for k, v in per_z_features.items() if k != "_attrs" and isinstance(v, torch.Tensor)} for z in range(Z)]
        out, _ = _stack_and_project_leaf_dict(slices, weight_key=weight_key, min_z_score=min_z_score)
        if "_attrs" in per_z_features:
            out["_attrs"] = dict(per_z_features["_attrs"])
        return out

    slices = list(per_z_features)
    if not slices:
        return {}
    if len(slices) == 1:
        return dict(slices[0])

    first = slices[0]
    sample_vals = [v for k, v in first.items() if k != "_attrs"]
    is_nested_channels = any(isinstance(v, dict) for v in sample_vals)

    if not is_nested_channels:
        out, _ = _stack_and_project_leaf_dict(slices, weight_key=weight_key, min_z_score=min_z_score)
        if "_attrs" in first:
            attrs = dict(first["_attrs"])
            attrs["z_projected_slices"] = len(slices)
            out["_attrs"] = attrs
        return out

    out_nested: Dict = {}
    for ch_key, ch_val in first.items():
        if ch_key == "_attrs":
            attrs = dict(ch_val)
            attrs["z_projected_slices"] = len(slices)
            out_nested["_attrs"] = attrs
        elif isinstance(ch_val, dict):
            ch_slices = [s[ch_key] for s in slices]
            proj_ch, _ = _stack_and_project_leaf_dict(ch_slices, weight_key=weight_key, min_z_score=min_z_score)
            out_nested[ch_key] = proj_ch
        elif isinstance(ch_val, torch.Tensor) and ch_key == "timeseries":
            out_nested[ch_key] = torch.stack([s[ch_key] for s in slices], dim=0).max(dim=0).values
    return out_nested
