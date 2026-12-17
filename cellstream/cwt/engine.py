"""
cellstream.cwt.engine

Self-contained PyTorch Continuous Wavelet Transform (CWT) engine for live-cell
and volumetric time-series microscopy.

Biological & Signal-Processing Overview
---------------------------------------
Unlike a whole-movie FFT (which assumes oscillations keep a constant frequency
and amplitude throughout an experiment), the Continuous Wavelet Transform slides
and dilates an oscillating wavelet filter across both time and scale:
  - Small `scales` probe fast oscillations (short periods, high mHz).
  - Large `scales` probe slow oscillations (long periods, low mHz).

Supported analytic and real wavelets (`SUPPORTED_WAVELETS`):
  - `"gmw"` (Generalized Morse Wavelet, default `gamma=3.0`, `beta=60.0`):
      `gamma` sets wavelet symmetry (`3.0` = Airy symmetric envelope), while
      `beta` controls the time-frequency trade-off (roughly proportional to the
      number of oscillatory cycles inside the wavelet packet). Use lower `beta`
      (`6`–`15`) to pinpoint brief signaling flashes or pulses in time, and
      higher `beta` (`30`–`60`) to measure steady oscillator frequencies cleanly.
  - `"morlet"`: Classic Gaussian-windowed complex sinusoid (`mu` carrier parameter).
  - `"bump"`: Compactly supported frequency-domain band-pass wavelet.
  - `"cmhat"` / `"hhhat"`: Complex Mexican-hat and Hilbert-Hermite pulse wavelets.
"""

from __future__ import annotations

import ast
import math
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_WAVELETS = ("gmw", "morlet", "bump", "cmhat", "hhhat")

_SCALES_CACHE: Dict[Tuple[Any, ...], np.ndarray] = {}
_PEAK_WC_CACHE: Dict[Tuple[Any, ...], Tuple[float, float]] = {}
_PSIH_CACHE: Dict[Tuple[Any, ...], Tuple[torch.Tensor, Optional[torch.Tensor], bool]] = {}
_MAX_PSIH_CACHE = 64


def p2up(n: int) -> Tuple[int, int, int]:
    """
    Compute the padded power-of-two FFT length `up = 2**(1 + round(log2(n)))`
    with symmetric boundary padding (`n1` left, `n2` right; extra sample placed
    on the left when `up - n` is odd) to suppress wrap-around edge ringing.
    """
    n_int = int(n)
    if n_int <= 1:
        up = 2
    else:
        up = int(2 ** (1 + np.round(np.log2(n_int))))
    n2 = int((up - n_int) // 2)
    n1 = int(up - n_int - n2)
    return up, n1, n2


def parse_wavelet_spec(
    wavelet: Any = "gmw",
    l1_norm: bool = True,
    *,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    mu: Optional[float] = None,
    s: Optional[float] = None,
    om: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Normalize any wavelet specification (`"gmw"`, `("gmw", {"beta": 60})`, or a
    TOML-serialized tuple string) into `(name, canonical_params_dict)`.
    """
    if isinstance(wavelet, str):
        w_strip = wavelet.strip()
        if w_strip.startswith("(") and w_strip.endswith(")"):
            try:
                wavelet = ast.literal_eval(w_strip)
            except Exception:
                pass

    raw_opts: Dict[str, Any] = {}
    if isinstance(wavelet, str):
        wname = wavelet.strip().lower()
    elif isinstance(wavelet, (tuple, list)) and len(wavelet) == 2 and isinstance(wavelet[0], str):
        wname = wavelet[0].strip().lower()
        if isinstance(wavelet[1], dict):
            raw_opts = dict(wavelet[1])
    else:
        raise TypeError(
            f"`wavelet` must be a wavelet name or `(name, dict)` tuple; got {type(wavelet)!r}"
        )

    if wname not in SUPPORTED_WAVELETS:
        raise ValueError(f"Unsupported wavelet {wname!r}. Supported: {SUPPORTED_WAVELETS}")

    if wname == "gmw":
        g_val = float(gamma if gamma is not None else raw_opts.get("gamma", 3.0))
        b_val = float(beta if beta is not None else raw_opts.get("beta", 60.0))
        if g_val <= 0 or b_val <= 0:
            raise ValueError(f"GMW requires `gamma > 0` and `beta > 0`; got gamma={g_val}, beta={b_val}")
        default_norm = "bandpass" if l1_norm else "energy"
        norm_val = str(raw_opts.get("norm", default_norm)).lower()
        centered = bool(raw_opts.get("centered_scale", False))
        params: Dict[str, Any] = {
            "gamma": g_val,
            "beta": b_val,
            "norm": norm_val,
            "centered_scale": centered,
        }
    elif wname == "morlet":
        mu_val = float(mu if mu is not None else raw_opts.get("mu", 13.4))
        params = {"mu": mu_val}
    elif wname == "bump":
        mu_val = float(mu if mu is not None else raw_opts.get("mu", 5.0))
        s_val = float(s if s is not None else raw_opts.get("s", 1.0))
        om_val = float(om if om is not None else raw_opts.get("om", 0.0))
        if s_val <= 0:
            raise ValueError(f"Bump wavelet requires `s > 0`; got s={s_val}")
        params = {"mu": mu_val, "s": s_val, "om": om_val}
    elif wname == "cmhat":
        mu_val = float(mu if mu is not None else raw_opts.get("mu", 1.0))
        s_val = float(s if s is not None else raw_opts.get("s", 1.0))
        if s_val <= 0:
            raise ValueError(f"cmhat wavelet requires `s > 0`; got s={s_val}")
        params = {"mu": mu_val, "s": s_val}
    elif wname == "hhhat":
        mu_val = float(mu if mu is not None else raw_opts.get("mu", 5.0))
        params = {"mu": mu_val}

    return wname, params


def _wavelet_cache_key(wname: str, params: Dict[str, Any]) -> Tuple[Any, ...]:
    return (wname, tuple(sorted(params.items())))


def _eval_wavelet_numpy(w: np.ndarray, wname: str, params: Dict[str, Any]) -> np.ndarray:
    """Evaluate Fourier-domain wavelet $\\hat{\\psi}(w)$ in float64/complex128 on CPU."""
    w_arr = np.asarray(w, dtype=np.float64)

    if wname == "gmw":
        gamma = float(params["gamma"])
        beta = float(params["beta"])
        norm = str(params.get("norm", "bandpass"))
        centered = bool(params.get("centered_scale", False))
        wc = (beta / gamma) ** (1.0 / gamma)
        w_eff = (w_arr * wc) if centered else w_arr
        pos = w_eff > 0.0
        w_safe = np.where(pos, w_eff, 1.0)
        if norm == "bandpass":
            log_norm = math.log(2.0) - beta * math.log(wc) + (wc ** gamma)
        else:
            r = (2.0 * beta + 1.0) / gamma
            log_norm = 0.5 * (
                math.log(2.0 * math.pi * gamma) + r * math.log(2.0) - math.lgamma(r)
            )
        log_psih = log_norm + beta * np.log(w_safe) - np.power(w_safe, gamma)
        # Clip extreme negative exponents cleanly to 0 without underflow warnings
        out = np.where(pos, np.exp(np.clip(log_psih, -745.0, 700.0)), 0.0)
        return out

    if wname == "morlet":
        mu = float(params["mu"])
        cs = (1.0 + math.exp(-(mu ** 2)) - 2.0 * math.exp(-0.75 * (mu ** 2))) ** -0.5
        ks = math.exp(-0.5 * (mu ** 2))
        c1 = math.sqrt(2.0) * cs * (math.pi ** 0.25)
        return c1 * (np.exp(-0.5 * np.square(w_arr - mu)) - ks * np.exp(-0.5 * np.square(w_arr)))

    if wname == "bump":
        mu = float(params["mu"])
        s = float(params["s"])
        om = float(params.get("om", 0.0))
        c0 = 0.999
        c1 = 0.443993816053287
        w_rel = (w_arr - mu) / s
        inside = np.abs(w_rel) < c0
        w_in = np.where(inside, w_rel, 0.0)
        env = np.where(inside, np.exp(-1.0 / (1.0 - np.square(w_in))) / (s * c1), 0.0)
        if om != 0.0:
            return env * np.exp((2.0j * math.pi * om) * w_arr)
        return env

    if wname == "cmhat":
        mu = float(params["mu"])
        s = float(params["s"])
        c1 = 2.0 * math.sqrt(2.0 / 3.0) * (math.pi ** -0.25)
        w_rel = w_arr - mu
        pos = w_rel >= 0.0
        w_safe = np.where(pos, w_rel, 0.0)
        return np.where(
            pos,
            c1 * (s ** 2.5) * np.square(w_safe) * np.exp(-0.5 * (s ** 2) * np.square(w_safe)),
            0.0,
        )

    if wname == "hhhat":
        mu = float(params["mu"])
        c1 = (2.0 / math.sqrt(5.0)) * (math.pi ** -0.25)
        w_rel = w_arr - mu
        factor = 1.0 + np.sign(w_rel)
        return np.where(
            w_rel > 0.0,
            c1 * w_rel * (1.0 + w_rel) * np.exp(-0.5 * np.square(w_rel)) * factor,
            0.0,
        )

    raise ValueError(f"Unsupported wavelet: {wname!r}")


def _xifn_numpy(scale: Union[float, np.ndarray], n_fft: int) -> np.ndarray:
    """Radian frequencies `[0, 1, ..., N//2, -(N - N//2 - 1), ..., -1] * (2*pi/N) * scale`."""
    k = np.arange(n_fft, dtype=np.float64)
    half = n_fft // 2
    xi_unit = np.where(k <= half, k, k - n_fft) * (2.0 * math.pi / float(n_fft))
    s_arr = np.asarray(scale, dtype=np.float64)
    if s_arr.ndim == 0:
        return float(s_arr) * xi_unit
    return s_arr.reshape(-1, 1) * xi_unit.reshape(1, -1)


def _find_wavelet_maximum(wname: str, params: Dict[str, Any]) -> Tuple[float, float]:
    """Locate `(w_peak, peak_val)` of the Fourier-domain wavelet over positive radian frequencies."""
    ck = _wavelet_cache_key(wname, params)
    if ck in _PEAK_WC_CACHE:
        return _PEAK_WC_CACHE[ck]

    step_size = 1e-3
    steps_per_search = 10000
    increment = steps_per_search * step_size
    largest_max = -1.0
    best_w = 0.0
    search_idx = 0

    while True:
        start = increment * search_idx
        end = start + increment
        grid = np.linspace(start, end, steps_per_search, endpoint=False)
        vals = np.abs(_eval_wavelet_numpy(grid, wname, params))
        cur_max = float(vals.max())
        if cur_max > largest_max:
            largest_max = cur_max
            best_w = float(grid[int(np.argmax(vals))])
        elif cur_max < largest_max:
            break
        search_idx += 1
        if grid[-1] > 1000.0:
            break

    _PEAK_WC_CACHE[ck] = (best_w, largest_max)
    return best_w, largest_max


def _continuous_peak_wc(wname: str, params: Dict[str, Any]) -> float:
    """Exact continuous peak radian frequency $\\omega_c$ for physical Hz <-> scale mapping."""
    if wname == "gmw":
        if params.get("centered_scale", False):
            return 1.0
        return float((float(params["beta"]) / float(params["gamma"])) ** (1.0 / float(params["gamma"])))
    w_est, _ = _find_wavelet_maximum(wname, params)
    # Refine around w_est to 1e-6 precision
    fine = np.linspace(max(0.0, w_est - 2e-3), w_est + 2e-3, 4001)
    vals = np.abs(_eval_wavelet_numpy(fine, wname, params))
    return float(fine[int(np.argmax(vals))])


def _find_first_occurrence(
    wname: str,
    params: Dict[str, Any],
    target_value: float,
    step_start: float = 0.0,
    step_limit: float = 1000.0,
    step_size: float = 1e-3,
    steps_per_search: int = 10000,
) -> float:
    """Scan radian frequency `w >= step_start` until `|Psi(w)|` first crosses `target_value`."""
    increment = steps_per_search * step_size
    search_idx = 0
    limit_exceeded = False

    while True:
        start = step_start + increment * search_idx
        end = start + increment
        grid = np.linspace(start, end, steps_per_search, endpoint=False)
        if grid[-1] > step_limit:
            limit_exceeded = True
            grid = np.clip(grid, None, step_limit)
        vals = np.abs(_eval_wavelet_numpy(grid, wname, params))
        mxdiff = float(np.abs(np.diff(vals)).max()) if len(vals) > 1 else 0.0
        diffs = np.abs(vals - target_value)
        if np.any(diffs <= mxdiff):
            return float(grid[int(np.argmin(diffs))])
        search_idx += 1
        if limit_exceeded:
            return float(grid[int(np.argmin(diffs))])


def _find_min_scale(wname: str, params: Dict[str, Any], cutoff: float = -0.5) -> float:
    """Smallest CWT scale before the wavelet's passband exceeds the Nyquist frequency (`pi`)."""
    w_peak, peak = _find_wavelet_maximum(wname, params)
    if cutoff > 0:
        s0, s1 = w_peak, 10.0 * w_peak
    else:
        s0, s1 = 0.0, w_peak
    w_cut = _find_first_occurrence(
        wname, params, target_value=abs(cutoff) * peak, step_start=s0, step_limit=max(s1, 1e-6)
    )
    return float(w_cut / math.pi)


def _find_max_scale(
    wname: str, params: Dict[str, Any], n_fft: int, bin_loc: int = 2, bin_amp: float = 1.0
) -> float:
    """Largest CWT scale whose Fourier support remains resolved above DC for length `n_fft`."""
    w_peak, _ = _find_wavelet_maximum(wname, params)
    scalec_ct = (4.0 / math.pi) * w_peak
    xi = _xifn_numpy(scalec_ct, n_fft)
    psih = np.abs(_eval_wavelet_numpy(xi[: n_fft // 2 + 1], wname, params))
    midx = int(np.argmax(psih))
    below = np.where(psih[: max(midx, 1)] < psih.max() * bin_amp)[0]
    idx_b = int(below[-1]) if len(below) > 0 else max(0, midx - 1)
    w_bin = float(xi[idx_b])
    denom = float(xi[min(bin_loc, len(xi) - 1)])
    if denom <= 0:
        return float(n_fft)
    return float(scalec_ct * (w_bin / denom))


def _find_max_scale_alt(
    wname: str,
    params: Dict[str, Any],
    n_fft: int,
    min_cutoff: float = 0.6,
    max_cutoff: float = 0.8,
) -> float:
    """Conservative upper scale bound keeping multiple wavelet oscillations inside `n_fft`."""
    w_peak, peak = _find_wavelet_maximum(wname, params)
    w_cut = _find_first_occurrence(
        wname, params, target_value=min_cutoff * peak, step_start=0.0, step_limit=w_peak
    )
    w_ltp = np.arange(w_cut, w_peak, step=1.0 / max(int(n_fft), 2))
    if len(w_ltp) < 3:
        return _find_max_scale(wname, params, n_fft, bin_loc=2, bin_amp=1.0)
    div_size = (w_peak - w_ltp[:-1]) * 2.0
    n_divs = w_ltp[:-1] / div_size
    drops = np.where(np.diff(n_divs % 1.0) < -0.8)[0]
    if len(drops) == 0:
        return _find_max_scale(wname, params, n_fft, bin_loc=2, bin_amp=1.0)
    div_scale = float(div_size[int(drops[0]) + 1])
    w_1div = math.pi / (float(n_fft) / 2.0)
    return float(div_scale / w_1div)


def _find_downsampling_scale(
    wname: str,
    params: Dict[str, Any],
    scales: np.ndarray,
    span: int = 5,
    tol: int = 3,
    nonzero_th: float = 0.02,
    nonzero_tol: float = 4.0,
    n_ref: int = 2048,
) -> Optional[int]:
    """Identify the scale index above which adjacent log-spaced wavelets become spectrally redundant."""
    xi = _xifn_numpy(scales, n_ref)[:, : n_ref // 2]
    psih = np.abs(_eval_wavelet_numpy(xi, wname, params))
    n_scales = len(psih)
    n_groups = n_scales - span - 1
    if n_groups <= 0:
        return None

    for i in range(n_groups):
        grp = psih[i : i + span]
        grp_max = grp.max(axis=1, keepdims=True)
        nonzeros = grp > (nonzero_th * grp_max)
        if (nonzeros.sum() / float(span)) > nonzero_tol:
            continue
        peaks = np.where(grp == grp_max)
        joint_peak = int(np.argmax(np.prod(grp, axis=0)))
        if np.abs(peaks[1] - joint_peak).sum() < tol:
            return i
    return None


def cwt_scalebounds(
    wavelet: Any,
    N: int,
    preset: Optional[str] = None,
    use_padded_N: bool = True,
) -> Tuple[float, float]:
    """Compute valid `(min_scale, max_scale)` bounds for signal length `N` and `wavelet`."""
    wname, params = parse_wavelet_spec(wavelet)
    if preset == "naive":
        return 1.0, float(N)
    m_len = p2up(int(N))[0] if use_padded_N else int(N)
    min_s = _find_min_scale(wname, params, cutoff=-0.5)
    if preset == "maximal":
        max_s = _find_max_scale(wname, params, m_len, bin_loc=2, bin_amp=1.0)
    else:
        max_s = _find_max_scale_alt(wname, params, m_len, min_cutoff=0.6, max_cutoff=0.8)
    if max_s <= min_s:
        max_s = max(min_s * 2.0, float(N))
    return float(min_s), float(max_s)


def process_scales(
    scales: Union[str, Sequence[float], np.ndarray, torch.Tensor],
    N: int,
    wavelet: Any = "gmw",
    nv: int = 32,
    use_padded_N: bool = True,
    downsample: int = 4,
) -> np.ndarray:
    """
    Generate or validate a 1D float32 CWT scale vector for recording length `N`.

    Supports `'log-piecewise'` (default; log-spaced at high/mid frequencies and
    coarsened at very large scales where adjacent DFT filters overlap), `'log'`
    (`nv` voices per octave), `'linear'`, `'log:maximal'`, or an explicit 1D array/tensor.
    """
    if isinstance(scales, torch.Tensor):
        arr = scales.detach().cpu().numpy().squeeze()
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError(f"`scales` array must be 1D; got shape {scales.shape}")
        return arr.astype(np.float32)

    if isinstance(scales, (np.ndarray, list, tuple)):
        arr = np.asarray(scales, dtype=np.float32).squeeze()
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError(f"`scales` array must be 1D; got shape {arr.shape}")
        return arr

    if not isinstance(scales, str):
        raise TypeError(f"`scales` must be a preset string or 1D array/tensor; got {type(scales)!r}")

    wname, params = parse_wavelet_spec(wavelet)
    nv_eff = int(nv) if nv is not None else 32
    if nv_eff < 1:
        raise ValueError(f"`nv` must be >= 1; got {nv}")

    cache_key = (_wavelet_cache_key(wname, params), int(N), scales, nv_eff, bool(use_padded_N), int(downsample))
    if cache_key in _SCALES_CACHE:
        return _SCALES_CACHE[cache_key].copy()

    preset: Optional[str] = None
    scaletype = scales.strip()
    if ":" in scaletype:
        scaletype, preset = scaletype.split(":", 1)
    elif scaletype == "log-piecewise":
        preset = "maximal"

    if scaletype not in ("log", "log-piecewise", "linear"):
        raise ValueError(f"Unsupported `scales` preset {scales!r}")

    min_s, max_s = cwt_scalebounds((wname, params), N=int(N), preset=preset, use_padded_N=use_padded_N)
    na = max(1, int(np.ceil(nv_eff * np.log2(max(max_s / max(min_s, 1e-12), 1.0 + 1e-9)))))
    mn_pow = int(np.floor(nv_eff * np.log2(max(min_s, 1e-12))))
    mx_pow = mn_pow + na

    if scaletype == "log":
        out = np.power(2.0, np.arange(mn_pow, mx_pow, dtype=np.float64) / float(nv_eff))
    elif scaletype == "log-piecewise":
        out = np.power(2.0, np.arange(mn_pow, mx_pow, dtype=np.float64) / float(nv_eff))
        ds_idx = _find_downsampling_scale(wname, params, out)
        if ds_idx is not None and int(downsample) > 1:
            s1 = out[:ds_idx]
            s2 = out[ds_idx + int(downsample) - 1 :: int(downsample)]
            out = np.hstack([s1, s2])
    else:
        lo = 2.0 ** (mn_pow / float(nv_eff))
        hi = 2.0 ** (mx_pow / float(nv_eff))
        n_lin = max(2, int(np.ceil(hi / max(lo, 1e-12))))
        out = np.linspace(lo, hi, n_lin, dtype=np.float64)

    out_f32 = out.astype(np.float32)
    _SCALES_CACHE[cache_key] = out_f32
    return out_f32.copy()


def scale_to_freq(
    scales: Union[float, Sequence[float], np.ndarray, torch.Tensor],
    wavelet: Any = "gmw",
    N: Optional[int] = None,
    fs: float = 1.0,
    padtype: Optional[str] = "reflect",
    mode: Literal["continuous", "discrete"] = "continuous",
) -> np.ndarray:
    """
    Convert CWT `scales` to physical frequencies in Hz (given frame rate `fs` in Hz).

    Note that wavelet scale is inversely proportional to frequency: smaller scales
    correspond to higher frequencies (shorter periods), while larger scales correspond
    to lower frequencies (longer periods).

    By default (`mode="continuous"`), maps scales smoothly via the exact continuous
    wavelet peak frequency $\\omega_c$:
        $f(s) = \\min(\\frac{\\omega_c f_s}{2\\pi s}, \\frac{f_s}{2})$
    Set `mode="discrete"` to quantize each scale to its nearest discrete FFT bin peak.
    """
    if isinstance(scales, torch.Tensor):
        s_arr = scales.detach().cpu().numpy().astype(np.float64).reshape(-1)
    elif np.ndim(scales) == 0:
        s_arr = np.array([float(scales)], dtype=np.float64)
    else:
        s_arr = np.asarray(scales, dtype=np.float64).reshape(-1)

    wname, params = parse_wavelet_spec(wavelet)
    fs_f = float(fs)

    if mode == "discrete":
        if N is None:
            raise ValueError("`N` is required when `mode='discrete'`.")
        n_pad = p2up(int(N))[0] if padtype is not None else int(N)
        xi = _xifn_numpy(s_arr, n_pad)
        psis = np.abs(_eval_wavelet_numpy(xi, wname, params))
        idxs = np.argmax(psis, axis=-1)
        half = n_pad // 2
        if np.any(idxs > half) or np.any(idxs == 0):
            n_psis = len(s_arr)
            for i, ix in enumerate(idxs):
                if ix > half or ix == 0:
                    idxs[i] = 1 if i > (n_psis // 2) else half
        return ((idxs.astype(np.float64) / float(n_pad)) * fs_f).astype(np.float32)

    w_peak = _continuous_peak_wc(wname, params)
    freqs = (w_peak * fs_f) / (2.0 * math.pi * np.maximum(s_arr, 1e-30))
    freqs = np.clip(freqs, 0.0, 0.5 * fs_f)
    return freqs.astype(np.float32)


def freq_to_scale(
    freqs_hz: Union[float, Sequence[float], np.ndarray, torch.Tensor],
    wavelet: Any = "gmw",
    fs: float = 1.0,
) -> np.ndarray:
    """Inverse of `scale_to_freq(..., mode='continuous')`: map Hz -> CWT scales."""
    if isinstance(freqs_hz, torch.Tensor):
        f_arr = freqs_hz.detach().cpu().numpy().astype(np.float64).reshape(-1)
    elif np.ndim(freqs_hz) == 0:
        f_arr = np.array([float(freqs_hz)], dtype=np.float64)
    else:
        f_arr = np.asarray(freqs_hz, dtype=np.float64).reshape(-1)

    if np.any(f_arr <= 0):
        raise ValueError("All `freqs_hz` values must be strictly positive.")
    wname, params = parse_wavelet_spec(wavelet)
    w_peak = _continuous_peak_wc(wname, params)
    scales = (w_peak * float(fs)) / (2.0 * math.pi * f_arr)
    return scales.astype(np.float32)


def _pad_traces_2d(
    x_2d: torch.Tensor, padtype: Optional[str], padlength: Optional[int] = None
) -> Tuple[torch.Tensor, int, int, int]:
    """Pad a `(B, T)` trace batch along time to suppress circular FFT boundary artifacts."""
    n_samples = int(x_2d.shape[-1])
    if padtype is None:
        return x_2d, n_samples, 0, 0

    if padlength is None:
        n_up, n1, n2 = p2up(n_samples)
    else:
        n_up = int(padlength)
        diff = n_up - n_samples
        if diff <= 0:
            return x_2d, n_samples, 0, 0
        if diff % 2 == 0:
            n1 = n2 = diff // 2
        else:
            n2 = diff // 2
            n1 = n2 + 1

    if padtype == "zero":
        xp = F.pad(x_2d, (n1, n2), mode="constant", value=0.0)
        return xp, n_up, n1, n2

    if padtype == "reflect":
        if n_samples >= 2 and n1 < n_samples and n2 < n_samples:
            xp = F.pad(x_2d.unsqueeze(1), (n1, n2), mode="reflect").squeeze(1)
            return xp, n_up, n1, n2
        # Multi-bounce fallback for tiny N (e.g., N < 6) where n1 >= N
        x_np = np.pad(x_2d.detach().cpu().numpy(), [(0, 0), (n1, n2)], mode="reflect")
        return torch.from_numpy(x_np).to(device=x_2d.device, dtype=x_2d.dtype), n_up, n1, n2

    if padtype == "replicate":
        xp = F.pad(x_2d.unsqueeze(1), (n1, n2), mode="replicate").squeeze(1)
        return xp, n_up, n1, n2

    if padtype == "wrap":
        if n1 < n_samples and n2 < n_samples:
            xp = F.pad(x_2d.unsqueeze(1), (n1, n2), mode="circular").squeeze(1)
            return xp, n_up, n1, n2
        x_np = np.pad(x_2d.detach().cpu().numpy(), [(0, 0), (n1, n2)], mode="wrap")
        return torch.from_numpy(x_np).to(device=x_2d.device, dtype=x_2d.dtype), n_up, n1, n2

    if padtype == "symmetric":
        x_np = x_2d.detach().cpu().numpy()
        xp_np = np.hstack([x_np[:, ::-1][:, -n1:], x_np, x_np[:, ::-1][:, :n2]])
        return torch.from_numpy(xp_np).to(device=x_2d.device, dtype=x_2d.dtype), n_up, n1, n2

    raise ValueError(
        f"Unsupported `padtype` {padtype!r}; expected one of "
        "('reflect', 'zero', 'symmetric', 'replicate', 'wrap', None)."
    )


def _get_cached_filterbank(
    wname: str,
    params: Dict[str, Any],
    scales_np: np.ndarray,
    n_fft: int,
    l1_norm: bool,
    device: torch.device,
    real_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
    """
    Build and cache the Fourier-domain wavelet bank in float64 on CPU (safe for
    CUDA, Apple MPS, and CPU) before moving to `(device, real_dtype)`.

    Returns `(psih_pos, psih_full_or_none, dc_is_zero)`:
      - When negative frequencies are identically zero (all analytic wavelets),
        `psih_pos` has shape `(n_scales, n_fft // 2 + 1)` and `psih_full_or_none` is `None`.
      - When negative frequencies are non-zero (e.g. very small-`mu` Morlet or
        `mu < s` Bump), `psih_full_or_none` has shape `(n_scales, n_fft)`.
    """
    scales_bytes = np.ascontiguousarray(scales_np, dtype=np.float32).tobytes()
    key = (
        _wavelet_cache_key(wname, params),
        scales_bytes,
        int(n_fft),
        bool(l1_norm),
        str(device),
        str(real_dtype),
    )
    if key in _PSIH_CACHE:
        return _PSIH_CACHE[key]

    s64 = np.asarray(scales_np, dtype=np.float64)
    xi_full = _xifn_numpy(s64, int(n_fft))  # (n_scales, n_fft)
    psih_np = _eval_wavelet_numpy(xi_full, wname, params)

    # Halve Nyquist bin for even-length FFTs to preserve analytic time-domain decay
    if n_fft % 2 == 0:
        psih_np[:, n_fft // 2] *= 0.5

    # L1 ("bandpass") normalization keeps equal-amplitude sinusoids at equal CWT peak height
    # across frequencies; L2 ("energy", l1_norm=False) scales filter responses by sqrt(scale).
    if not l1_norm:
        psih_np = psih_np * np.sqrt(s64)[:, None]

    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    target_dtype = complex_dtype if np.iscomplexobj(psih_np) else real_dtype

    half = n_fft // 2
    neg_max = float(np.max(np.abs(psih_np[:, half + 1 :]))) if (half + 1 < n_fft) else 0.0
    dc_is_zero = bool(np.max(np.abs(psih_np[:, 0])) == 0.0)

    if neg_max > 0.0:
        psih_full = torch.from_numpy(np.ascontiguousarray(psih_np)).to(
            device=device, dtype=target_dtype
        )
        psih_pos = psih_full[:, : half + 1]
        entry = (psih_pos, psih_full, dc_is_zero)
    else:
        psih_pos = torch.from_numpy(np.ascontiguousarray(psih_np[:, : half + 1])).to(
            device=device, dtype=target_dtype
        )
        entry = (psih_pos, None, dc_is_zero)

    if len(_PSIH_CACHE) >= _MAX_PSIH_CACHE:
        _PSIH_CACHE.pop(next(iter(_PSIH_CACHE)))
    _PSIH_CACHE[key] = entry
    return entry


class CellStreamCWT(nn.Module):
    """
    Self-contained pure-PyTorch Continuous Wavelet Transform (`nn.Module`).

    Supports specifying either:
      - physical target frequencies `freqs_hz` (with sampling rate `fs`), or
      - explicit `scales` (1D tensor/array or preset `'log-piecewise'`, `'log'`, `'linear'`).
    """

    def __init__(
        self,
        freqs_hz: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None,
        fs: float = 1.0,
        scales: Optional[Union[str, Sequence[float], np.ndarray, torch.Tensor]] = None,
        wavelet: Any = "gmw",
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        mu: Optional[float] = None,
        nv: int = 32,
        l1_norm: bool = True,
        padtype: Optional[str] = "reflect",
        batch_chunk: int = 512,
    ) -> None:
        super().__init__()
        if scales is None and freqs_hz is None:
            scales = "log-piecewise"

        self.fs = float(fs)
        self.nv = int(nv)
        self.l1_norm = bool(l1_norm)
        self.padtype = padtype
        self.batch_chunk = max(1, int(batch_chunk))

        wname, params = parse_wavelet_spec(
            wavelet, l1_norm=self.l1_norm, beta=beta, gamma=gamma, mu=mu
        )
        self.wavelet_name = wname
        self.wavelet_params = params
        self.wc = _continuous_peak_wc(wname, params)

        self._scales_preset: Optional[str] = None
        if freqs_hz is not None and scales is None:
            s_np = freq_to_scale(freqs_hz, wavelet=(wname, params), fs=self.fs)
            f_np = np.asarray(freqs_hz, dtype=np.float32).reshape(-1)
            self.register_buffer("scales", torch.from_numpy(s_np))
            self.register_buffer("freqs_hz", torch.from_numpy(f_np))
        elif isinstance(scales, str):
            self._scales_preset = scales
            self.register_buffer("scales", torch.empty(0, dtype=torch.float32), persistent=False)
            self.register_buffer("freqs_hz", torch.empty(0, dtype=torch.float32), persistent=False)
        else:
            s_np = process_scales(scales, N=2, wavelet=(wname, params), nv=self.nv)
            f_np = scale_to_freq(s_np, wavelet=(wname, params), fs=self.fs)
            self.register_buffer("scales", torch.from_numpy(s_np))
            self.register_buffer("freqs_hz", torch.from_numpy(f_np))

    def resolve_scales(self, n_samples: int) -> np.ndarray:
        """Resolve the 1D float32 wavelet scale grid for a trace of length `n_samples`."""
        if self._scales_preset is not None:
            return process_scales(
                self._scales_preset,
                N=int(n_samples),
                wavelet=(self.wavelet_name, self.wavelet_params),
                nv=self.nv,
            )
        return self.scales.detach().cpu().numpy().astype(np.float32)

    def forward(
        self,
        x: torch.Tensor,
        detrend_mean: bool = False,
        output: Literal["complex", "magnitude", "power"] = "complex",
        out_device: Optional[torch.device] = None,
        rpadded: bool = False,
    ) -> torch.Tensor:
        """
        Compute the Continuous Wavelet Transform of real fluorescence traces `x`
        of shape `(..., T)` -> `(..., n_scales, T)`.

        For `output="complex"`, `|Wx|` measures instantaneous oscillation amplitude
        and `angle(Wx)` (in `[-pi, pi]` radians) tracks instantaneous cycle phase.
        """
        if x.ndim < 1 or x.shape[-1] < 2:
            raise ValueError(f"Expected input shape `(..., T)` with T >= 2; got {tuple(x.shape)}")

        lead_shape = x.shape[:-1]
        n_samples = int(x.shape[-1])
        use_f64 = (x.dtype == torch.float64) and (x.device.type != "mps")
        real_dtype = torch.float64 if use_f64 else torch.float32
        complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

        x_2d = x.to(dtype=real_dtype).reshape(-1, n_samples)
        scales_np = self.resolve_scales(n_samples)
        n_scales = int(len(scales_np))
        n_traces = int(x_2d.shape[0])

        if self.padtype is not None:
            n_fft = p2up(n_samples)[0]
        else:
            n_fft = n_samples

        psih_pos, psih_full, dc_is_zero = _get_cached_filterbank(
            self.wavelet_name,
            self.wavelet_params,
            scales_np,
            n_fft=n_fft,
            l1_norm=self.l1_norm,
            device=x_2d.device,
            real_dtype=real_dtype,
        )

        # When DC response is identically 0 and padtype is not zero-pad, subtracting per-trace mean
        # cancels out identically in Wx while preserving float32 FFT mantissa precision on uint16 baselines.
        stabilize_mean = detrend_mean or (dc_is_zero and self.padtype in ("reflect", "replicate", "wrap", "symmetric", None))

        out_t = n_fft if rpadded else n_samples
        target_dev = out_device if out_device is not None else x_2d.device
        out_dtype = complex_dtype if output == "complex" else real_dtype
        out = torch.empty((n_traces, n_scales, out_t), dtype=out_dtype, device=target_dev)

        max_chunk = min(self.batch_chunk, n_traces)
        spec_buf = (
            torch.zeros((max_chunk, n_scales, n_fft), dtype=complex_dtype, device=x_2d.device)
            if psih_full is None
            else torch.empty((max_chunk, n_scales, n_fft), dtype=complex_dtype, device=x_2d.device)
        )
        wx_buf = torch.empty((max_chunk, n_scales, n_fft), dtype=complex_dtype, device=x_2d.device)

        for start in range(0, n_traces, self.batch_chunk):
            end = min(start + self.batch_chunk, n_traces)
            b_len = end - start
            chunk = x_2d[start:end]
            if stabilize_mean:
                chunk = chunk - chunk.mean(dim=-1, keepdim=True)

            xp, _, pad_left, _ = _pad_traces_2d(chunk, self.padtype)
            cur_spec = spec_buf[:b_len]
            wx_full = wx_buf[:b_len]

            if psih_full is None:
                # Analytic wavelets vanish at negative frequencies: multiply half-spectrum rfft
                # and invert via complex ifft to obtain the complex analytic wavelet response Wx.
                xh = torch.fft.rfft(xp, n=n_fft, dim=-1)
                torch.mul(xh.unsqueeze(1), psih_pos.unsqueeze(0), out=cur_spec[:, :, : xh.shape[-1]])
                torch.fft.ifft(cur_spec, n=n_fft, dim=-1, out=wx_full)
            else:
                # Wavelets with residual negative-frequency support require full-spectrum FFT convolution.
                xh = torch.fft.fft(xp, n=n_fft, dim=-1)
                torch.mul(xh.unsqueeze(1), psih_full.unsqueeze(0), out=cur_spec)
                torch.fft.ifft(cur_spec, n=n_fft, dim=-1, out=wx_full)

            # Trim symmetric boundary padding so output frames align 1:1 with input movie frames.
            wx = wx_full if rpadded else wx_full[..., pad_left : pad_left + n_samples]

            if output == "magnitude":
                res = wx.abs()
            elif output == "power":
                res = wx.real.square() + wx.imag.square()
            else:
                res = wx

            out[start:end] = res.to(device=target_dev, non_blocking=True)

        return out.reshape(*lead_shape, n_scales, out_t)


def cwt(
    x: Union[np.ndarray, torch.Tensor],
    wavelet: Any = "gmw",
    scales: Union[str, Sequence[float], np.ndarray, torch.Tensor] = "log-piecewise",
    fs: Optional[float] = None,
    t: Optional[Union[Sequence[float], np.ndarray, torch.Tensor]] = None,
    nv: int = 32,
    l1_norm: bool = True,
    derivative: bool = False,
    padtype: Optional[str] = "reflect",
    rpadded: bool = False,
    vectorized: bool = True,
    astensor: Optional[bool] = None,
    batch_chunk: int = 512,
    device: Optional[Union[str, torch.device]] = None,
    **_: Any,
) -> Union[
    Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]],
    Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]],
]:
    """
    Compute the Continuous Wavelet Transform of 1D `(T,)`, 2D `(B, T)`, or N-D `(..., T)`
    NumPy arrays or PyTorch tensors across CUDA, Apple Silicon (`mps`), or CPU.

    Returns `(Wx, scales)` (or `(Wx, scales, dWx)` if `derivative=True`), where
    `|Wx|` gives instantaneous amplitude and `angle(Wx)` gives instantaneous phase.
    """
    is_input_tensor = isinstance(x, torch.Tensor)
    if astensor is None:
        return_tensor = is_input_tensor or (device is not None)
    else:
        return_tensor = bool(astensor) and (is_input_tensor or device is not None)

    if is_input_tensor:
        if device is not None:
            target_dev = torch.device(device)
            if target_dev.type == "mps" and x.dtype == torch.float64:
                x_t = x.to(dtype=torch.float32).to(device=target_dev)
            else:
                x_t = x.to(device=target_dev)
        else:
            x_t = x
    else:
        arr = np.asarray(x)
        if np.any(~np.isfinite(arr)):
            arr = np.where(np.isfinite(arr), arr, 0.0)
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        if target_dev.type == "mps" and arr.dtype == np.float64:
            arr = arr.astype(np.float32, copy=False)
        x_t = torch.as_tensor(arr, device=target_dev)

    if x_t.ndim < 1 or x_t.shape[-1] < 2:
        raise ValueError(f"`x` must have shape `(..., T)` with T >= 2; got {tuple(x_t.shape)}")

    wname, params = parse_wavelet_spec(wavelet, l1_norm=l1_norm)
    n_samples = int(x_t.shape[-1])
    scales_np = process_scales(scales, N=n_samples, wavelet=(wname, params), nv=nv)

    engine = CellStreamCWT(
        scales=scales_np,
        fs=float(fs) if fs is not None else 1.0,
        wavelet=(wname, params),
        nv=nv,
        l1_norm=l1_norm,
        padtype=padtype,
        batch_chunk=batch_chunk if vectorized else 1,
    )
    wx_t = engine(x_t, output="complex", rpadded=rpadded)

    dwx_t: Optional[torch.Tensor] = None
    if derivative:
        if t is not None:
            t_arr = np.asarray(t, dtype=np.float64).reshape(-1)
            dt = float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else 1.0
        elif fs is not None:
            dt = 1.0 / float(fs)
        else:
            dt = 1.0

        real_dtype = torch.float64 if x_t.dtype == torch.float64 else torch.float32
        complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
        x_2d = x_t.to(dtype=real_dtype).reshape(-1, n_samples)
        n_fft = p2up(n_samples)[0] if padtype is not None else n_samples
        psih_pos, psih_full, _ = _get_cached_filterbank(
            wname, params, scales_np, n_fft=n_fft, l1_norm=l1_norm, device=x_2d.device, real_dtype=real_dtype
        )
        xi_1 = torch.from_numpy(_xifn_numpy(1.0, n_fft)).to(device=x_2d.device, dtype=real_dtype)
        deriv_mult_full = (1j / dt) * xi_1.to(complex_dtype)

        out_t = n_fft if rpadded else n_samples
        dwx_flat = torch.empty((x_2d.shape[0], len(scales_np), out_t), dtype=complex_dtype, device=x_2d.device)
        for start in range(0, x_2d.shape[0], engine.batch_chunk):
            end = min(start + engine.batch_chunk, x_2d.shape[0])
            xp, _, pad_left, _ = _pad_traces_2d(x_2d[start:end], padtype)
            xh = torch.fft.fft(xp, n=n_fft, dim=-1)
            if psih_full is None:
                ps_f = torch.zeros((len(scales_np), n_fft), dtype=complex_dtype, device=x_2d.device)
                ps_f[:, : psih_pos.shape[-1]] = psih_pos
            else:
                ps_f = psih_full.to(complex_dtype)
            dspec = xh.unsqueeze(1) * (ps_f * deriv_mult_full.unsqueeze(0)).unsqueeze(0)
            dw = torch.fft.ifft(dspec, n=n_fft, dim=-1)
            dwx_flat[start:end] = dw if rpadded else dw[..., pad_left : pad_left + n_samples]
        dwx_t = dwx_flat.reshape(*x_t.shape[:-1], len(scales_np), out_t)

    if return_tensor:
        scales_out: Union[torch.Tensor, np.ndarray] = torch.from_numpy(scales_np).to(device=wx_t.device)
        if derivative:
            return wx_t, scales_out, dwx_t  # type: ignore[return-value]
        return wx_t, scales_out

    wx_np = wx_t.detach().cpu().numpy()
    if derivative:
        assert dwx_t is not None
        return wx_np, scales_np, dwx_t.detach().cpu().numpy()
    return wx_np, scales_np


def cwt_subband_and_stats(
    x_2d: torch.Tensor,
    min_scale: int,
    max_scale: int,
    *,
    need_power_sum: bool = True,
    need_mean_std: bool = False,
    wavelet: Any = "gmw",
    scales: Union[str, Sequence[float], np.ndarray, torch.Tensor] = "log-piecewise",
    nv: int = 32,
    l1_norm: bool = True,
    padtype: Optional[str] = "reflect",
    batch_chunk: int = 512,
) -> Tuple[
    torch.Tensor,
    np.ndarray,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """
    Memory-bounded CWT evaluation for `query_cwt_block`:
      - When broadband statistics (`need_power_sum` or `need_mean_std`) are NOT needed,
        evaluates ONLY `scales[min_scale:max_scale]` directly (5-10x less compute & VRAM).
      - When broadband statistics ARE needed, computes all scales in `batch_chunk` slices,
        accumulating `|Wx|.sum(dim=1)`, `|Wx|.mean(dim=1)`, and `|Wx|.std(dim=1)` inside each
        chunk and retaining only `Wx[:, min_scale:max_scale, :]` so the full 3D `(B, n_scales, T)`
        complex tensor is never materialized at once.
    """
    n_traces, n_samples = int(x_2d.shape[0]), int(x_2d.shape[1])
    wname, params = parse_wavelet_spec(wavelet, l1_norm=l1_norm)
    all_scales = process_scales(scales, N=n_samples, wavelet=(wname, params), nv=nv)
    n_total_scales = int(len(all_scales))

    s0 = max(0, min(int(min_scale), n_total_scales))
    s1 = max(s0, min(int(max_scale), n_total_scales))
    sub_scales = all_scales[s0:s1]

    if not need_power_sum and not need_mean_std:
        if len(sub_scales) == 0:
            real_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
            complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
            empty = torch.empty((n_traces, 0, n_samples), dtype=complex_dtype, device=x_2d.device)
            return empty, all_scales, None, None, None
        engine = CellStreamCWT(
            scales=sub_scales,
            wavelet=(wname, params),
            nv=nv,
            l1_norm=l1_norm,
            padtype=padtype,
            batch_chunk=batch_chunk,
        )
        twx_sub = engine(x_2d, output="complex")
        return twx_sub, all_scales, None, None, None

    real_dtype = torch.float64 if x_2d.dtype == torch.float64 else torch.float32
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    x_work = x_2d.to(dtype=real_dtype)

    n_fft = p2up(n_samples)[0] if padtype is not None else n_samples
    psih_pos, psih_full, dc_is_zero = _get_cached_filterbank(
        wname,
        params,
        all_scales,
        n_fft=n_fft,
        l1_norm=l1_norm,
        device=x_work.device,
        real_dtype=real_dtype,
    )
    stabilize_mean = dc_is_zero and padtype in ("reflect", "replicate", "wrap", "symmetric", None)

    twx_sub = torch.empty((n_traces, s1 - s0, n_samples), dtype=complex_dtype, device=x_work.device)
    power_sums = (
        torch.empty((n_traces, 1, n_samples), dtype=real_dtype, device=x_work.device)
        if need_power_sum
        else None
    )
    full_means = (
        torch.empty((n_traces, 1, n_samples), dtype=real_dtype, device=x_work.device)
        if need_mean_std
        else None
    )
    full_stds = (
        torch.empty((n_traces, 1, n_samples), dtype=real_dtype, device=x_work.device)
        if need_mean_std
        else None
    )

    chunk_sz = max(1, int(batch_chunk))
    max_chunk = min(chunk_sz, n_traces)
    spec_buf = (
        torch.zeros((max_chunk, n_total_scales, n_fft), dtype=complex_dtype, device=x_work.device)
        if psih_full is None
        else torch.empty((max_chunk, n_total_scales, n_fft), dtype=complex_dtype, device=x_work.device)
    )
    wx_buf = torch.empty((max_chunk, n_total_scales, n_fft), dtype=complex_dtype, device=x_work.device)
    mag_buf = torch.empty((max_chunk, n_total_scales, n_samples), dtype=real_dtype, device=x_work.device)

    for start in range(0, n_traces, chunk_sz):
        end = min(start + chunk_sz, n_traces)
        b_len = end - start
        chunk = x_work[start:end]
        if stabilize_mean:
            chunk = chunk - chunk.mean(dim=-1, keepdim=True)

        xp, _, pad_left, _ = _pad_traces_2d(chunk, padtype)
        cur_spec = spec_buf[:b_len]
        wx_full = wx_buf[:b_len]

        if psih_full is None:
            xh = torch.fft.rfft(xp, n=n_fft, dim=-1)
            torch.mul(xh.unsqueeze(1), psih_pos.unsqueeze(0), out=cur_spec[:, :, : xh.shape[-1]])
            torch.fft.ifft(cur_spec, n=n_fft, dim=-1, out=wx_full)
        else:
            xh = torch.fft.fft(xp, n=n_fft, dim=-1)
            torch.mul(xh.unsqueeze(1), psih_full.unsqueeze(0), out=cur_spec)
            torch.fft.ifft(cur_spec, n=n_fft, dim=-1, out=wx_full)

        wx = wx_full[..., pad_left : pad_left + n_samples]
        twx_sub[start:end] = wx[:, s0:s1, :]

        mag = mag_buf[:b_len]
        torch.abs(wx, out=mag)
        if full_means is not None and full_stds is not None:
            std_c, mean_c = torch.std_mean(mag, dim=1, keepdim=True)
            full_means[start:end] = mean_c
            full_stds[start:end] = std_c
            if power_sums is not None:
                torch.mul(mean_c, float(n_total_scales), out=power_sums[start:end])
        elif power_sums is not None:
            torch.sum(mag, dim=1, keepdim=True, out=power_sums[start:end])

    return twx_sub, all_scales, power_sums, full_means, full_stds
