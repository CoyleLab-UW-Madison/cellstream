"""
cellstream.registration

Image and mask registration utilities for aligning time-resolved stacks,
including pure-PyTorch wave-safe DoG + FPN-suppressed phase correlation and
nearest-neighbor label mask warping.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .utils import downsample

logger = logging.getLogger(__name__)


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian filter on `(..., H, W)` float tensor."""
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel_1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    orig_shape = x.shape
    H, W = orig_shape[-2], orig_shape[-1]
    flat = x.reshape(-1, 1, H, W)
    k_h = kernel_1d.view(1, 1, -1, 1)
    k_w = kernel_1d.view(1, 1, 1, -1)

    pad_y = min(radius, max(0, H - 1))
    pad_x = min(radius, max(0, W - 1))
    if pad_y > 0:
        flat = F.pad(flat, (0, 0, pad_y, pad_y), mode="reflect")
        if pad_y < radius:
            k_h = kernel_1d[radius - pad_y : radius + pad_y + 1].view(1, 1, -1, 1)
            k_h = k_h / k_h.sum()
        flat = F.conv2d(flat, k_h)
    if pad_x > 0:
        flat = F.pad(flat, (pad_x, pad_x, 0, 0), mode="reflect")
        if pad_x < radius:
            k_w = kernel_1d[radius - pad_x : radius + pad_x + 1].view(1, 1, 1, -1)
            k_w = k_w / k_w.sum()
        flat = F.conv2d(flat, k_w)
    return flat.reshape(orig_shape)


def _preprocess_for_registration(
    frames: torch.Tensor,
    dog_sigma: Tuple[float, float] = (2.0, 18.0),
    suppress_col_fpn: bool = True,
) -> torch.Tensor:
    """Apply column-median FPN suppression, DoG bandpass filtering, and 2D Hann windowing."""
    x = frames.float()
    if suppress_col_fpn:
        x = x - x.median(dim=-2, keepdim=True).values

    s_low, s_high = float(dog_sigma[0]), float(dog_sigma[1])
    if s_high > s_low > 0:
        # Clamp large sigma safely relative to small synthetic frames
        min_dim = min(x.shape[-2], x.shape[-1])
        s_eff_high = min(s_high, max(s_low + 0.5, min_dim / 4.0))
        x = _gaussian_blur_2d(x, s_low) - _gaussian_blur_2d(x, s_eff_high)
    elif s_low > 0:
        x = _gaussian_blur_2d(x, s_low)

    x = x - x.mean(dim=(-2, -1), keepdim=True)
    wy = torch.hann_window(x.shape[-2], dtype=x.dtype, device=x.device).view(1, -1, 1)
    wx = torch.hann_window(x.shape[-1], dtype=x.dtype, device=x.device).view(1, 1, -1)
    return x * (wy * wx)


def _upsampled_dft_phase_corr(
    mov: torch.Tensor,
    ref: torch.Tensor,
    upsample_factor: int = 10,
    max_shift_px: Optional[float] = None,
) -> torch.Tensor:
    """
    Compute subpixel `(dy, dx)` shifts aligning `mov` (`(N, H, W)`) to `ref` (`(H, W)`).
    Positive `(dy, dx)` indicates `mov` is shifted by `(+dy, +dx)` relative to `ref`.
    """
    N, H, W = mov.shape
    device = mov.device
    F_ref = torch.fft.fft2(ref.float())
    F_mov = torch.fft.fft2(mov.float())
    cross = F_mov * torch.conj(F_ref).unsqueeze(0)
    cross_norm = cross / cross.abs().clamp(min=1e-12)

    cc = torch.fft.ifft2(cross_norm).real  # (N, H, W)

    fy_idx = torch.fft.fftfreq(H, d=1.0, device=device) * H
    fx_idx = torch.fft.fftfreq(W, d=1.0, device=device) * W

    if max_shift_px is not None:
        lim = float(max_shift_px)
        valid_mask = (fy_idx.abs().view(H, 1) <= lim) & (fx_idx.abs().view(1, W) <= lim)
        cc = cc.masked_fill(~valid_mask.unsqueeze(0), -1e9)

    flat_idx = cc.view(N, -1).argmax(dim=-1)
    iy_raw = flat_idx // W
    ix_raw = flat_idx % W
    # Map wrapped FFT lags to signed [-H/2, H/2)
    sy_int = torch.where(iy_raw > H // 2, iy_raw - H, iy_raw).float()
    sx_int = torch.where(ix_raw > W // 2, ix_raw - W, ix_raw).float()

    up = max(1, int(upsample_factor))
    if up <= 1:
        return torch.stack([sy_int, sx_int], dim=-1)

    fy_freq = torch.fft.fftfreq(H, d=1.0, device=device)
    fx_freq = torch.fft.fftfreq(W, d=1.0, device=device)
    n_sub = int(math.ceil(up * 1.5))
    offsets = torch.arange(-n_sub // 2, -n_sub // 2 + n_sub, dtype=torch.float32, device=device) / float(up)

    shifts_out = torch.empty((N, 2), dtype=torch.float32, device=device)
    for t in range(N):
        cand_y = sy_int[t] + offsets  # (M,)
        cand_x = sx_int[t] + offsets  # (M,)
        # Kernel evaluating R * exp(+2j * pi * (fy*y + fx*x))
        ky = torch.exp(2j * math.pi * cand_y.unsqueeze(1) * fy_freq.unsqueeze(0))  # (M, H)
        kx = torch.exp(2j * math.pi * fx_freq.unsqueeze(1) * cand_x.unsqueeze(0))  # (W, M)
        sub_cc = (ky @ cross_norm[t] @ kx).real
        best_flat = int(sub_cc.argmax().item())
        by = best_flat // len(cand_x)
        bx = best_flat % len(cand_x)
        shifts_out[t, 0] = cand_y[by]
        shifts_out[t, 1] = cand_x[bx]
    return shifts_out


def compute_wave_safe_shifts(
    img: torch.Tensor,
    reg_channel: int = 0,
    dt_s: float = 1.0,
    temporal_block_s: Optional[float] = None,
    dog_sigma: Tuple[float, float] = (2.0, 18.0),
    suppress_col_fpn: bool = True,
    upsample_factor: int = 10,
    max_shift_px: Optional[float] = None,
    two_pass: bool = True,
) -> torch.Tensor:
    """
    Compute wave-safe subpixel translation shifts `(T, 2)` as `(dy, dx)` in pixels
    using optional temporal-block medians (averaging out traveling waves), column-median
    sCMOS FPN suppression, Difference-of-Gaussians bandpass filtering, and 2-pass bounded
    phase cross-correlation. Runs cleanly on CPU or CUDA without external dependencies.
    """
    if img.dim() == 3:
        frames = img.float()
    elif img.dim() == 4:
        frames = img[:, int(reg_channel), :, :].float()
    else:
        raise ValueError(f"Expected 3D (T, Y, X) or 4D (T, C, Y, X) tensor, got {img.dim()}D.")

    T, H, W = frames.shape
    if T <= 1:
        return torch.zeros((T, 2), dtype=torch.float32, device=img.device)

    use_blocks = False
    block_frames = 1
    if temporal_block_s is not None and float(temporal_block_s) > 0 and float(dt_s) > 0:
        block_frames = max(1, int(round(float(temporal_block_s) / float(dt_s))))
        if 1 < block_frames < T // 2:
            use_blocks = True

    if use_blocks:
        blocks = []
        centers = []
        for s in range(0, T, block_frames):
            e = min(s + block_frames, T)
            if e - s < max(1, block_frames // 2) and blocks:
                blocks[-1] = torch.cat([blocks[-1], frames[s:e]], dim=0)
                centers[-1] = 0.5 * (centers[-1] + (s + e - 1) * 0.5)
            else:
                blocks.append(frames[s:e])
                centers.append(0.5 * (s + e - 1))
        work_raw = torch.stack([b.median(dim=0).values for b in blocks], dim=0)
    else:
        work_raw = frames

    # Pass 1: align relative to initial frame/block (waves smoothed when blocked)
    prep = _preprocess_for_registration(work_raw, dog_sigma=dog_sigma, suppress_col_fpn=suppress_col_fpn)
    shifts_work = _upsampled_dft_phase_corr(
        prep,
        prep[0],
        upsample_factor=upsample_factor,
        max_shift_px=max_shift_px,
    )
    shifts_work = shifts_work - shifts_work[0:1]

    if two_pass and work_raw.shape[0] >= 3:
        aligned_p1, _ = apply_shifts_to_image(
            work_raw.unsqueeze(1),
            shifts_work,
            mode="bilinear",
            padding_mode="reflection",
        )
        ref_clean = aligned_p1[:, 0].median(dim=0).values
        prep_ref = _preprocess_for_registration(
            ref_clean.unsqueeze(0), dog_sigma=dog_sigma, suppress_col_fpn=suppress_col_fpn
        )[0]
        shifts_p2 = _upsampled_dft_phase_corr(
            prep,
            prep_ref,
            upsample_factor=upsample_factor,
            max_shift_px=max_shift_px,
        )
        # Preserve pass-1 reference origin without single-frame jitter
        origin_offset = (shifts_p2 - shifts_work).median(dim=0, keepdim=True).values
        shifts_work = shifts_p2 - origin_offset

    if not use_blocks:
        return shifts_work

    # Interpolate block shifts back to full T frames
    t_grid = torch.arange(T, dtype=torch.float32, device=img.device)
    c_np = np.asarray(centers, dtype=np.float64)
    s_np = shifts_work.detach().cpu().numpy()
    dy_interp = np.interp(t_grid.cpu().numpy(), c_np, s_np[:, 0])
    dx_interp = np.interp(t_grid.cpu().numpy(), c_np, s_np[:, 1])
    return torch.from_numpy(np.stack([dy_interp, dx_interp], axis=-1).astype(np.float32)).to(img.device)


def apply_shifts_to_image(
    img: torch.Tensor,
    shifts_yx: torch.Tensor,
    mode: str = "bicubic",
    padding_mode: str = "reflection",
    chunk_frames: int = 128,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """
    Apply `(T, 2)` `(dy, dx)` registration shifts to `(T, C, H, W)` or `(T, H, W)` tensor
    in bounded temporal chunks using `torch.nn.functional.grid_sample`.
    Returns `(warped_tensor, valid_box_y0_y1_x0_x1)`.
    """
    squeeze_c = False
    if img.dim() == 3:
        work = img.unsqueeze(1)
        squeeze_c = True
    elif img.dim() == 4:
        work = img
    else:
        raise ValueError(f"Expected 3D or 4D image tensor, got {img.dim()}D.")

    T, C, H, W = work.shape
    shifts = torch.as_tensor(shifts_yx, dtype=torch.float32, device=work.device)
    if shifts.shape != (T, 2):
        raise ValueError(f"Expected shifts shape ({T}, 2), got {tuple(shifts.shape)}")

    # Valid interior box unaffected by border extrapolation
    max_neg_y = max(0, int(math.ceil(-float(shifts[:, 0].min().item()))))
    max_pos_y = max(0, int(math.ceil(float(shifts[:, 0].max().item()))))
    max_neg_x = max(0, int(math.ceil(-float(shifts[:, 1].min().item()))))
    max_pos_x = max(0, int(math.ceil(float(shifts[:, 1].max().item()))))
    valid_box = (
        min(H - 1, max_neg_y),
        max(1, H - max_pos_y),
        min(W - 1, max_neg_x),
        max(1, W - max_pos_x),
    )

    if float(shifts.abs().max().item()) < 1e-4:
        return (work.squeeze(1) if squeeze_c else work.clone()), (0, H, 0, W)

    out_chunks = []
    step = max(1, int(chunk_frames))
    denom_x = max(1.0, float(W - 1))
    denom_y = max(1.0, float(H - 1))
    interp_mode = mode if work.is_floating_point() else "nearest"
    orig_dtype = work.dtype

    for s in range(0, T, step):
        e = min(s + step, T)
        n_c = e - s
        theta = torch.zeros((n_c, 2, 3), dtype=torch.float32, device=work.device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = 2.0 * shifts[s:e, 1] / denom_x
        theta[:, 1, 2] = 2.0 * shifts[s:e, 0] / denom_y
        grid = F.affine_grid(theta, (n_c, C, H, W), align_corners=True)
        warped = F.grid_sample(
            work[s:e].float(),
            grid,
            mode=interp_mode,
            padding_mode=padding_mode,
            align_corners=True,
        )
        if not orig_dtype.is_floating_point:
            warped = warped.round().to(dtype=orig_dtype)
        else:
            warped = warped.to(dtype=orig_dtype)
        out_chunks.append(warped)

    out = torch.cat(out_chunks, dim=0)
    return (out.squeeze(1) if squeeze_c else out), valid_box


def warp_label_masks(
    masks: Union[torch.Tensor, np.ndarray],
    shifts_yx: Union[torch.Tensor, np.ndarray],
    zero_invalid_border: bool = True,
) -> torch.Tensor:
    """
    Nearest-neighbor warp integer 2D `(Y, X)` or 3D `(T, Y, X)` segmentation label masks
    using `shifts_yx` `(T, 2)` without blending adjacent label IDs.
    """
    was_np = not isinstance(masks, torch.Tensor)
    m_t = torch.as_tensor(np.asarray(masks) if was_np else masks)
    shifts = torch.as_tensor(shifts_yx, dtype=torch.float32, device=m_t.device)
    T = int(shifts.shape[0])

    if m_t.dim() == 2:
        if float(shifts.abs().max().item()) < 1e-4:
            return m_t.clone()
        m_3d = m_t.unsqueeze(0).expand(T, -1, -1).contiguous()
    elif m_t.dim() == 3:
        m_3d = m_t
    else:
        raise ValueError(f"Expected 2D (Y, X) or 3D (T, Y, X) masks, got {m_t.dim()}D.")

    orig_dtype = m_3d.dtype
    warped, valid_box = apply_shifts_to_image(
        m_3d.float(),
        shifts,
        mode="nearest",
        padding_mode="zeros",
    )
    warped_int = warped.round().to(dtype=orig_dtype if not orig_dtype.is_floating_point else torch.int32)
    if zero_invalid_border:
        y0, y1, x0, x1 = valid_box
        H, W = warped_int.shape[-2], warped_int.shape[-1]
        if y0 > 0:
            warped_int[:, :y0, :] = 0
        if y1 < H:
            warped_int[:, y1:, :] = 0
        if x0 > 0:
            warped_int[:, :, :x0] = 0
        if x1 < W:
            warped_int[:, :, x1:] = 0
    return warped_int


def register_wave_safe(
    img: torch.Tensor,
    masks: Optional[Union[torch.Tensor, np.ndarray]] = None,
    reg_channel: int = 0,
    dt_s: float = 1.0,
    temporal_block_s: Optional[float] = None,
    dog_sigma: Tuple[float, float] = (2.0, 18.0),
    suppress_col_fpn: bool = True,
    upsample_factor: int = 10,
    max_shift_px: Optional[float] = None,
    drift_threshold_px: float = 0.0,
    mode: str = "bicubic",
    padding_mode: str = "reflection",
    return_shifts: bool = False,
):
    """
    Register `(T, C, H, W)` image stack (and optional 2D/3D label masks) using wave-safe
    DoG + FPN-suppressed phase cross-correlation.
    """
    shifts = compute_wave_safe_shifts(
        img,
        reg_channel=reg_channel,
        dt_s=dt_s,
        temporal_block_s=temporal_block_s,
        dog_sigma=dog_sigma,
        suppress_col_fpn=suppress_col_fpn,
        upsample_factor=upsample_factor,
        max_shift_px=max_shift_px,
        two_pass=True,
    )
    max_drift = float(shifts.abs().max().item()) if shifts.numel() > 0 else 0.0
    if max_drift < float(drift_threshold_px):
        reg_img = img
        reg_masks = torch.as_tensor(masks) if (masks is not None and not isinstance(masks, torch.Tensor)) else masks
    else:
        reg_img, _ = apply_shifts_to_image(img, shifts, mode=mode, padding_mode=padding_mode)
        if masks is None:
            reg_masks = None
        else:
            m_t = torch.as_tensor(masks) if not isinstance(masks, torch.Tensor) else masks
            # Static 2D masks are anchored in reference frame 0; only 3D (T, Y, X) tracked masks warp per-frame
            reg_masks = warp_label_masks(m_t, shifts) if m_t.dim() == 3 else m_t.clone()

    if masks is not None and return_shifts:
        return reg_img, reg_masks, shifts
    if masks is not None:
        return reg_img, reg_masks
    if return_shifts:
        return reg_img, shifts
    return reg_img


def register_and_transform_image_timeseries(
    img,
    reg_channel=0,
    downsample_factor=0.25,
    return_tmats=False,
    padding_mode="reflection",
    registration_mode="RIGID_BODY",
    reference_mode="previous",
    **wave_safe_kwargs,
):
    """
    Performs image registration on a multi-channel time-series stack.
    Supports ``registration_mode="WAVE_SAFE"`` (pure-PyTorch DoG phase correlation)
    as well as StackReg modes, falling back cleanly to wave-safe registration when
    `pystackreg` is unavailable.
    """
    from .utils import normalize_dims

    img = normalize_dims(img, 1)
    if not img.is_floating_point():
        img = img.float()

    if str(registration_mode).upper() in ("WAVE_SAFE", "PHASE", "PHASE_CORR"):
        reg_img, shifts = register_wave_safe(
            img,
            reg_channel=reg_channel,
            padding_mode=padding_mode,
            return_shifts=True,
            **wave_safe_kwargs,
        )
        if return_tmats:
            return reg_img, shifts.detach().cpu().numpy()
        return reg_img

    try:
        from pystackreg import StackReg
    except ImportError:
        logger.warning("pystackreg not installed; falling back to wave-safe phase registration.")
        reg_img, shifts = register_wave_safe(
            img,
            reg_channel=reg_channel,
            padding_mode=padding_mode,
            return_shifts=True,
            **wave_safe_kwargs,
        )
        if return_tmats:
            return reg_img, shifts.detach().cpu().numpy()
        return reg_img

    N, C, H, W = img.shape

    for_registration = img[:, reg_channel, :, :]
    for_registration_ds = downsample(for_registration, downsample_factor).cpu().numpy()

    sr_mode = getattr(StackReg, registration_mode)
    sr = StackReg(sr_mode)
    tmats = sr.register_stack(for_registration_ds, reference=reference_mode)

    upsample_by = 1.0 / downsample_factor
    tmats[:, 0, 2] *= upsample_by
    tmats[:, 1, 2] *= upsample_by

    tmats_tensor = torch.as_tensor(tmats, dtype=torch.float32, device=img.device)
    theta = torch.zeros((N, 2, 3), dtype=torch.float32, device=img.device)

    A = tmats_tensor[:, 0, 0]
    B = tmats_tensor[:, 0, 1]
    tx = tmats_tensor[:, 0, 2]
    D = tmats_tensor[:, 1, 0]
    E = tmats_tensor[:, 1, 1]
    ty = tmats_tensor[:, 1, 2]

    h_ratio = (H - 1) / (W - 1)
    w_ratio = (W - 1) / (H - 1)

    theta[:, 0, 0] = A
    theta[:, 0, 1] = B * h_ratio
    theta[:, 0, 2] = A + B * h_ratio - 1 + 2.0 * tx / (W - 1)

    theta[:, 1, 0] = D * w_ratio
    theta[:, 1, 1] = E
    theta[:, 1, 2] = D * w_ratio + E - 1 + 2.0 * ty / (H - 1)

    grid = F.affine_grid(theta, img.size(), align_corners=True)
    img_reg = F.grid_sample(img, grid, align_corners=True, padding_mode=padding_mode)

    if return_tmats:
        return img_reg, tmats
    return img_reg


# =========================================================================
# 3D Volumetric Wave-Safe Registration (dZ, dY, dX)
# =========================================================================


def _gaussian_1d_kernel(sigma: float, radius: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    return k / k.sum().clamp(min=1e-12)


def _gaussian_blur_3d(x: torch.Tensor, sigma_zyx: Tuple[float, float, float]) -> torch.Tensor:
    """Separable 3D Gaussian filter on `(..., Z, H, W)` float tensor."""
    sz, sy, sx = [float(s) for s in sigma_zyx]
    if sz <= 0.0 and sy <= 0.0 and sx <= 0.0:
        return x

    orig_shape = x.shape
    Z, H, W = int(orig_shape[-3]), int(orig_shape[-2]), int(orig_shape[-1])
    flat = x.reshape(-1, 1, Z, H, W)

    if sz > 0.0 and Z > 2:
        rz = min(max(1, int(math.ceil(3.0 * sz))), Z - 1)
        kz = _gaussian_1d_kernel(sz, rz, flat.dtype, flat.device).view(1, 1, -1, 1, 1)
        flat = F.pad(flat, (0, 0, 0, 0, rz, rz), mode="reflect")
        flat = F.conv3d(flat, kz)
    if sy > 0.0 and H > 2:
        ry = min(max(1, int(math.ceil(3.0 * sy))), H - 1)
        ky = _gaussian_1d_kernel(sy, ry, flat.dtype, flat.device).view(1, 1, 1, -1, 1)
        flat = F.pad(flat, (0, 0, ry, ry, 0, 0), mode="reflect")
        flat = F.conv3d(flat, ky)
    if sx > 0.0 and W > 2:
        rx = min(max(1, int(math.ceil(3.0 * sx))), W - 1)
        kx = _gaussian_1d_kernel(sx, rx, flat.dtype, flat.device).view(1, 1, 1, 1, -1)
        flat = F.pad(flat, (rx, rx, 0, 0, 0, 0), mode="reflect")
        flat = F.conv3d(flat, kx)

    return flat.reshape(orig_shape)


def _tukey_window_1d(length: int, alpha: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Pure-PyTorch 1D Tukey (tapered cosine) window preserving interior signal weight."""
    n = int(length)
    if n <= 2 or alpha <= 0.0:
        return torch.ones((n,), dtype=dtype, device=device)
    a = min(1.0, float(alpha))
    idx = torch.arange(n, dtype=dtype, device=device)
    x = idx / float(n - 1)
    w = torch.ones((n,), dtype=dtype, device=device)
    left = x < (0.5 * a)
    right = x > (1.0 - 0.5 * a)
    w = torch.where(left, 0.5 * (1.0 + torch.cos(2.0 * math.pi / a * (x - 0.5 * a))), w)
    w = torch.where(right, 0.5 * (1.0 + torch.cos(2.0 * math.pi / a * (x - 1.0 + 0.5 * a))), w)
    return w


def _preprocess_for_registration_3d(
    vols: torch.Tensor,
    dog_sigma_zyx: Tuple[float, float, float] = (0.5, 2.0, 2.0),
    dog_high_ratio: float = 6.0,
    suppress_col_fpn: bool = True,
) -> torch.Tensor:
    """Apply column-median FPN suppression, 3D/XY DoG bandpass filtering, and 3D Tukey windowing."""
    x = vols.float()
    if suppress_col_fpn:
        x = x - x.median(dim=-2, keepdim=True).values

    _, Z, H, W = x.shape
    sz, sy, sx = [float(s) for s in dog_sigma_zyx]
    sz_low = min(sz, max(0.0, (Z - 1) / 8.0)) if Z >= 4 else 0.0
    sy_high = min(sy * float(dog_high_ratio), max(sy + 0.5, H / 4.0)) if sy > 0.0 else 0.0
    sx_high = min(sx * float(dog_high_ratio), max(sx + 0.5, W / 4.0)) if sx > 0.0 else 0.0

    if sy > 0.0 or sx > 0.0 or sz_low > 0.0:
        x_low = _gaussian_blur_3d(x, (sz_low, sy, sx))
        # High-pass in XY so axial Z profiles remain sharp and unbiased across thin stacks
        x_high = _gaussian_blur_3d(x, (sz_low, sy_high, sx_high))
        x = x_low - x_high

    x = x - x.mean(dim=(-3, -2, -1), keepdim=True)
    wz = _tukey_window_1d(Z, 0.25, x.dtype, x.device)
    wy = _tukey_window_1d(H, 0.25, x.dtype, x.device)
    wx = _tukey_window_1d(W, 0.25, x.dtype, x.device)
    return x * (wz.view(1, Z, 1, 1) * wy.view(1, 1, H, 1) * wx.view(1, 1, 1, W))


def _upsampled_dft_phase_corr_3d(
    mov: torch.Tensor,
    ref: torch.Tensor,
    upsample_factor: int = 8,
    max_shift_zyx: Optional[Tuple[float, float, float]] = None,
    chunk_n: int = 24,
) -> torch.Tensor:
    """
    Compute sub-voxel `(dz, dy, dx)` shifts aligning 3D volumes `mov` `(N, Z, H, W)` to `ref` `(Z, H, W)`.
    Positive `(dz, dy, dx)` means `mov` is shifted by `(+dz, +dy, +dx)` relative to `ref`.
    """
    N, Z, H, W = mov.shape
    device = mov.device
    F_ref_conj = torch.conj(torch.fft.fftn(ref.float(), dim=(-3, -2, -1))).unsqueeze(0)

    fz_idx = torch.fft.fftfreq(Z, d=1.0, device=device) * Z
    fy_idx = torch.fft.fftfreq(H, d=1.0, device=device) * H
    fx_idx = torch.fft.fftfreq(W, d=1.0, device=device) * W
    valid: Optional[torch.Tensor] = None
    if max_shift_zyx is not None:
        lz, ly, lx = [float(v) for v in max_shift_zyx]
        valid = (
            (fz_idx.abs().view(Z, 1, 1) <= lz)
            & (fy_idx.abs().view(1, H, 1) <= ly)
            & (fx_idx.abs().view(1, 1, W) <= lx)
        ).unsqueeze(0)

    up = max(1, int(upsample_factor))
    shifts_out = torch.empty((N, 3), dtype=torch.float32, device=device)

    fz_freq = torch.fft.fftfreq(Z, d=1.0, device=device)
    fy_freq = torch.fft.fftfreq(H, d=1.0, device=device)
    fx_freq = torch.fft.fftfreq(W, d=1.0, device=device)
    n_sub = int(math.ceil(up * 1.5))
    offsets = torch.arange(-n_sub // 2, -n_sub // 2 + n_sub, dtype=torch.float32, device=device) / float(up)
    M = len(offsets)
    hw = H * W
    step = max(1, int(chunk_n))

    for s in range(0, N, step):
        e = min(s + step, N)
        nb = e - s
        F_mov = torch.fft.fftn(mov[s:e].float(), dim=(-3, -2, -1))
        cross = F_mov * F_ref_conj
        reg_eps = 0.005 * cross.abs().amax(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-12)
        cross_norm = cross / (cross.abs() + reg_eps)
        cc = torch.fft.ifftn(cross_norm, dim=(-3, -2, -1)).real  # (nb, Z, H, W)
        if valid is not None:
            cc = cc.masked_fill(~valid, -1e9)

        flat_idx = cc.view(nb, -1).argmax(dim=-1)
        iz_raw = flat_idx // hw
        rem = flat_idx % hw
        iy_raw = rem // W
        ix_raw = rem % W

        sz_int = torch.where(iz_raw > Z // 2, iz_raw - Z, iz_raw).float()
        sy_int = torch.where(iy_raw > H // 2, iy_raw - H, iy_raw).float()
        sx_int = torch.where(ix_raw > W // 2, ix_raw - W, ix_raw).float()

        if up <= 1:
            shifts_out[s:e] = torch.stack([sz_int, sy_int, sx_int], dim=-1)
            continue

        cpx_dtype = cross_norm.dtype
        for t in range(nb):
            cand_z = sz_int[t] + offsets
            cand_y = sy_int[t] + offsets
            cand_x = sx_int[t] + offsets
            kz = torch.exp(2j * math.pi * cand_z.unsqueeze(1) * fz_freq.unsqueeze(0)).to(cpx_dtype)
            ky = torch.exp(2j * math.pi * cand_y.unsqueeze(1) * fy_freq.unsqueeze(0)).to(cpx_dtype)
            kx = torch.exp(2j * math.pi * cand_x.unsqueeze(1) * fx_freq.unsqueeze(0)).to(cpx_dtype)
            sub_cc = torch.einsum("mz,zyx,ny,px->mnp", kz, cross_norm[t], ky, kx).real
            best_flat = int(sub_cc.argmax().item())
            bz = best_flat // (M * M)
            rem_sub = best_flat % (M * M)
            by = rem_sub // M
            bx = rem_sub % M
            shifts_out[s + t, 0] = cand_z[bz] if Z > 1 else 0.0
            shifts_out[s + t, 1] = cand_y[by]
            shifts_out[s + t, 2] = cand_x[bx]
    return shifts_out


def _smooth_shifts_1d(shifts: torch.Tensor, sigma_frames: float) -> torch.Tensor:
    T = int(shifts.shape[0])
    sig = float(sigma_frames)
    if sig <= 0.0 or T < 5:
        return shifts - shifts[0:1]
    rad = min(max(1, int(math.ceil(2.5 * sig))), max(1, (T - 1) // 2))
    k = _gaussian_1d_kernel(sig, rad, shifts.dtype, shifts.device).view(1, 1, -1)
    s_in = shifts.T.unsqueeze(1)  # (3, 1, T)
    s_pad = F.pad(s_in, (rad, rad), mode="reflect")
    sm = F.conv1d(s_pad, k).squeeze(1).T
    return sm - sm[0:1]


def compute_wave_safe_shifts_3d(
    vol: torch.Tensor,
    reg_channel: int = 0,
    dt_s: float = 1.0,
    temporal_block_s: Optional[float] = 30.0,
    smooth_sigma_frames: float = 2.0,
    dog_sigma_zyx: Tuple[float, float, float] = (0.8, 2.0, 2.0),
    suppress_col_fpn: bool = True,
    upsample_factor: int = 8,
    max_shift_zyx: Optional[Tuple[float, float, float]] = None,
    two_pass: bool = True,
    return_raw: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Compute wave-safe sub-voxel 3D rigid translation shifts `(T, 3)` as `(dz, dy, dx)`
    using temporal-block median averaging (suppressing intracellular traveling waves),
    3D DoG + column-median FPN suppression, and 2-pass upsampled 3D phase correlation.
    """
    if vol.dim() == 4:
        frames = vol.float()
    elif vol.dim() == 5:
        frames = vol[:, :, int(reg_channel), :, :].float()
    else:
        raise ValueError(f"Expected 4D (T, Z, Y, X) or 5D (T, Z, C, Y, X) tensor, got {vol.dim()}D.")

    T = int(frames.shape[0])
    if T <= 1:
        z = torch.zeros((T, 3), dtype=torch.float32, device=vol.device)
        return (z, z.clone()) if return_raw else z

    use_blocks = False
    block_frames = 1
    if temporal_block_s is not None and float(temporal_block_s) > 0 and float(dt_s) > 0:
        block_frames = max(1, int(round(float(temporal_block_s) / float(dt_s))))
        if 1 < block_frames < T // 2:
            use_blocks = True

    if use_blocks:
        blocks = []
        centers = []
        for s in range(0, T, block_frames):
            e = min(s + block_frames, T)
            if e - s < max(1, block_frames // 2) and blocks:
                blocks[-1] = torch.cat([blocks[-1], frames[s:e]], dim=0)
                centers[-1] = 0.5 * (centers[-1] + (s + e - 1) * 0.5)
            else:
                blocks.append(frames[s:e])
                centers.append(0.5 * (s + e - 1))
        work_raw = torch.stack([b.median(dim=0).values for b in blocks], dim=0)
    else:
        work_raw = frames

    prep = _preprocess_for_registration_3d(
        work_raw, dog_sigma_zyx=dog_sigma_zyx, suppress_col_fpn=suppress_col_fpn
    )
    shifts_work = _upsampled_dft_phase_corr_3d(
        prep,
        prep[0],
        upsample_factor=upsample_factor,
        max_shift_zyx=max_shift_zyx,
    )
    shifts_work = shifts_work - shifts_work[0:1]

    if two_pass and work_raw.shape[0] >= 3:
        aligned_p1, _ = apply_shifts_to_volume_3d(
            work_raw.unsqueeze(2),
            shifts_work,
            mode="bilinear",
            padding_mode="border",
        )
        ref_clean = aligned_p1[:, :, 0].median(dim=0).values
        prep_ref = _preprocess_for_registration_3d(
            ref_clean.unsqueeze(0), dog_sigma_zyx=dog_sigma_zyx, suppress_col_fpn=suppress_col_fpn
        )[0]
        shifts_p2 = _upsampled_dft_phase_corr_3d(
            prep,
            prep_ref,
            upsample_factor=upsample_factor,
            max_shift_zyx=max_shift_zyx,
        )
        origin_offset = (shifts_p2 - shifts_work).median(dim=0, keepdim=True).values
        shifts_work = shifts_p2 - origin_offset

    if use_blocks:
        t_grid = np.arange(T, dtype=np.float64)
        c_np = np.asarray(centers, dtype=np.float64)
        s_np = shifts_work.detach().cpu().numpy()
        raw_np = np.stack([np.interp(t_grid, c_np, s_np[:, d]) for d in range(3)], axis=-1)
        raw_shifts = torch.from_numpy(raw_np.astype(np.float32)).to(vol.device)
    else:
        raw_shifts = shifts_work

    raw_shifts = raw_shifts - raw_shifts[0:1]
    smooth_shifts = _smooth_shifts_1d(raw_shifts, sigma_frames=smooth_sigma_frames)
    if return_raw:
        return smooth_shifts, raw_shifts
    return smooth_shifts


def apply_shifts_to_volume_3d(
    vol: torch.Tensor,
    shifts_zyx: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "border",
    chunk_frames: int = 32,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int, int]]:
    """
    Apply `(T, 3)` `(dz, dy, dx)` shifts to a 4D `(T, Z, Y, X)` or 5D `(T, Z, C, Y, X)`
    volume using 5D trilinear/nearest `grid_sample`.
    Returns `(warped_vol, valid_box_z0_z1_y0_y1_x0_x1)`.
    """
    squeeze_c = False
    if vol.dim() == 4:
        work = vol.unsqueeze(2)  # (T, Z, 1, H, W)
        squeeze_c = True
    elif vol.dim() == 5:
        work = vol
    else:
        raise ValueError(f"Expected 4D (T, Z, Y, X) or 5D (T, Z, C, Y, X) tensor, got {vol.dim()}D.")

    T, Z, C, H, W = work.shape
    shifts = torch.as_tensor(shifts_zyx, dtype=torch.float32, device=work.device)
    if shifts.shape != (T, 3):
        raise ValueError(f"Expected shifts shape ({T}, 3), got {tuple(shifts.shape)}")

    max_neg_z = max(0, int(math.ceil(-float(shifts[:, 0].min().item()))))
    max_pos_z = max(0, int(math.ceil(float(shifts[:, 0].max().item()))))
    max_neg_y = max(0, int(math.ceil(-float(shifts[:, 1].min().item()))))
    max_pos_y = max(0, int(math.ceil(float(shifts[:, 1].max().item()))))
    max_neg_x = max(0, int(math.ceil(-float(shifts[:, 2].min().item()))))
    max_pos_x = max(0, int(math.ceil(float(shifts[:, 2].max().item()))))
    valid_box = (
        min(Z - 1, max_neg_z),
        max(1, Z - max_pos_z),
        min(H - 1, max_neg_y),
        max(1, H - max_pos_y),
        min(W - 1, max_neg_x),
        max(1, W - max_pos_x),
    )

    if float(shifts.abs().max().item()) < 1e-4:
        return (work.squeeze(2) if squeeze_c else work.clone()), (0, Z, 0, H, 0, W)

    # PyTorch 5D grid_sample supports mode in ("bilinear", "nearest") and padding_mode in ("border", "zeros")
    req_mode = str(mode).lower()
    if not work.is_floating_point() or req_mode == "nearest":
        interp_mode = "nearest"
    else:
        interp_mode = "bilinear"
    pad_mode = "zeros" if str(padding_mode).lower() == "zeros" else "border"

    denom_z = max(1.0, float(Z - 1))
    denom_y = max(1.0, float(H - 1))
    denom_x = max(1.0, float(W - 1))
    orig_dtype = work.dtype
    step = max(1, int(chunk_frames))
    out_chunks = []

    for s in range(0, T, step):
        e = min(s + step, T)
        n_c = e - s
        theta = torch.zeros((n_c, 3, 4), dtype=torch.float32, device=work.device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 2, 2] = 1.0
        # affine_grid last 3 dims map row0->X, row1->Y, row2->Z
        theta[:, 0, 3] = 2.0 * shifts[s:e, 2] / denom_x
        theta[:, 1, 3] = 2.0 * shifts[s:e, 1] / denom_y
        theta[:, 2, 3] = (2.0 * shifts[s:e, 0] / denom_z) if Z > 1 else 0.0

        grid = F.affine_grid(theta, (n_c, C, Z, H, W), align_corners=True)
        # Convert (n_c, Z, C, H, W) -> (n_c, C, Z, H, W)
        sub_nczhw = work[s:e].permute(0, 2, 1, 3, 4).float()
        warped_nczhw = F.grid_sample(
            sub_nczhw,
            grid,
            mode=interp_mode,
            padding_mode=pad_mode,
            align_corners=True,
        )
        warped_tzchw = warped_nczhw.permute(0, 2, 1, 3, 4)
        if not orig_dtype.is_floating_point:
            warped_tzchw = warped_tzchw.round().to(dtype=orig_dtype)
        else:
            warped_tzchw = warped_tzchw.to(dtype=orig_dtype)
        out_chunks.append(warped_tzchw)

    out = torch.cat(out_chunks, dim=0)
    return (out.squeeze(2) if squeeze_c else out), valid_box


def warp_label_masks_3d(
    masks: Union[torch.Tensor, np.ndarray],
    shifts_zyx: Union[torch.Tensor, np.ndarray],
    zero_invalid_border: bool = True,
) -> torch.Tensor:
    """
    Nearest-neighbor warp 3D `(Z, Y, X)` or 4D `(T, Z, Y, X)` segmentation label masks
    using `(T, 3)` `(dz, dy, dx)` shifts without blending adjacent integer labels.
    """
    m_t = torch.as_tensor(np.asarray(masks) if not isinstance(masks, torch.Tensor) else masks)
    shifts = torch.as_tensor(shifts_zyx, dtype=torch.float32, device=m_t.device)
    T = int(shifts.shape[0])

    if m_t.dim() == 3:
        if float(shifts.abs().max().item()) < 1e-4:
            return m_t.clone()
        m_4d = m_t.unsqueeze(0).expand(T, -1, -1, -1).contiguous()
    elif m_t.dim() == 4:
        m_4d = m_t
    else:
        raise ValueError(f"Expected 3D (Z, Y, X) or 4D (T, Z, Y, X) masks, got {m_t.dim()}D.")

    orig_dtype = m_4d.dtype
    warped, valid_box = apply_shifts_to_volume_3d(
        m_4d.float(),
        shifts,
        mode="nearest",
        padding_mode="zeros",
    )
    warped_int = warped.round().to(dtype=orig_dtype if not orig_dtype.is_floating_point else torch.int32)
    if zero_invalid_border:
        z0, z1, y0, y1, x0, x1 = valid_box
        Z, H, W = warped_int.shape[-3:]
        if z0 > 0:
            warped_int[:, :z0, :, :] = 0
        if z1 < Z:
            warped_int[:, z1:, :, :] = 0
        if y0 > 0:
            warped_int[:, :, :y0, :] = 0
        if y1 < H:
            warped_int[:, :, y1:, :] = 0
        if x0 > 0:
            warped_int[:, :, :, :x0] = 0
        if x1 < W:
            warped_int[:, :, :, x1:] = 0
    return warped_int


def register_wave_safe_3d(
    vol: torch.Tensor,
    masks: Optional[Union[torch.Tensor, np.ndarray]] = None,
    reg_channel: int = 0,
    dt_s: float = 1.0,
    temporal_block_s: Optional[float] = 30.0,
    smooth_sigma_frames: float = 2.0,
    dog_sigma_zyx: Tuple[float, float, float] = (0.8, 2.0, 2.0),
    suppress_col_fpn: bool = True,
    upsample_factor: int = 8,
    max_shift_zyx: Optional[Tuple[float, float, float]] = None,
    drift_threshold_vox: float = 0.0,
    padding_mode: str = "border",
    return_shifts: bool = False,
):
    """
    Register a 5D `(T, Z, C, Y, X)` (or 4D `(T, Z, Y, X)`) volume using wave-averaged
    3D DoG + FPN-suppressed phase cross-correlation `(dZ, dY, dX)`.
    """
    shifts, raw_shifts = compute_wave_safe_shifts_3d(
        vol,
        reg_channel=reg_channel,
        dt_s=dt_s,
        temporal_block_s=temporal_block_s,
        smooth_sigma_frames=smooth_sigma_frames,
        dog_sigma_zyx=dog_sigma_zyx,
        suppress_col_fpn=suppress_col_fpn,
        upsample_factor=upsample_factor,
        max_shift_zyx=max_shift_zyx,
        two_pass=True,
        return_raw=True,
    )
    max_drift = float(shifts.abs().max().item()) if shifts.numel() > 0 else 0.0
    if max_drift < float(drift_threshold_vox):
        reg_vol = vol
        reg_masks = torch.as_tensor(masks) if (masks is not None and not isinstance(masks, torch.Tensor)) else masks
    else:
        reg_vol, _ = apply_shifts_to_volume_3d(vol, shifts, mode="bilinear", padding_mode=padding_mode)
        if masks is None:
            reg_masks = None
        else:
            m_t = torch.as_tensor(masks) if not isinstance(masks, torch.Tensor) else masks
            reg_masks = warp_label_masks_3d(m_t, shifts) if m_t.dim() == 4 else m_t.clone()

    if masks is not None and return_shifts:
        return reg_vol, reg_masks, shifts
    if masks is not None:
        return reg_vol, reg_masks
    if return_shifts:
        return reg_vol, shifts
    return reg_vol


def build_shifts_3d_dataframe(
    shifts_zyx: Union[torch.Tensor, np.ndarray],
    raw_shifts_zyx: Optional[Union[torch.Tensor, np.ndarray]] = None,
    dt_s: float = 1.0,
    voxel_um: Optional[Dict[str, Optional[float]]] = None,
    pool_xy: int = 1,
) -> pd.DataFrame:
    """Format 3D `(dz, dy, dx)` shifts into a tidy per-frame physical and pixel telemetry table."""
    s_np = shifts_zyx.detach().cpu().numpy() if isinstance(shifts_zyx, torch.Tensor) else np.asarray(shifts_zyx, dtype=np.float64)
    r_np = (
        raw_shifts_zyx.detach().cpu().numpy()
        if isinstance(raw_shifts_zyx, torch.Tensor)
        else (np.asarray(raw_shifts_zyx, dtype=np.float64) if raw_shifts_zyx is not None else s_np)
    )
    T = int(s_np.shape[0])
    dz_um = float((voxel_um or {}).get("z") or 1.0)
    dy_um = float((voxel_um or {}).get("y") or 1.0)
    dx_um = float((voxel_um or {}).get("x") or 1.0)
    pf = max(1, int(pool_xy))

    return pd.DataFrame(
        {
            "t_idx": np.arange(T, dtype=np.int64),
            "time_min": np.arange(T, dtype=np.float64) * float(dt_s) / 60.0,
            "raw_dz_planes": r_np[:, 0],
            "raw_dy_pool_px": r_np[:, 1],
            "raw_dx_pool_px": r_np[:, 2],
            "dz_planes": s_np[:, 0],
            "dy_pool_px": s_np[:, 1],
            "dx_pool_px": s_np[:, 2],
            "dz_um": s_np[:, 0] * dz_um,
            "dy_um": s_np[:, 1] * dy_um,
            "dx_um": s_np[:, 2] * dx_um,
            "dy_raw_px": s_np[:, 1] * pf,
            "dx_raw_px": s_np[:, 2] * pf,
        }
    )
