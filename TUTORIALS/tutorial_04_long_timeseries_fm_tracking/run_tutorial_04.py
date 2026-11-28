"""Tutorial 04 Companion Script: Long-Timeseries Lazy Streaming, Wave Navigator Scout, GPU STFT & CWT Flashes.

Usage:
  python run_tutorial_04.py          # Headless end-to-end 22-hour benchmark, CSVs & summary PNGs
  python run_tutorial_04.py --gui    # Launch napari-cellstream pre-loaded lazily with u2os_nls_minde_22h.ome.tif
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib

if "--gui" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
import torch

warnings.filterwarnings("ignore")

TUTORIAL_DIR = Path(__file__).resolve().parent
REPO_CS = TUTORIAL_DIR.parent.parent
REPO_NAP = REPO_CS.parent / "napari-cellstream"
for p in (REPO_CS, REPO_NAP):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cellstream.io import LazyMovieStream
from cellstream.cwt.utils import generate_cwt_image_cellstreams
from cellstream.manifolds import classify_fm_states_and_slow_mod, clean_frequency_series_otsu
from cellstream.metadata import freq_mhz_to_cwt_scales, freq_mhz_to_fft_bins
from cellstream.stft.utils import generate_stft_image_cellstreams

DEFAULT_MOVIE = TUTORIAL_DIR / "u2os_nls_minde_22h.ome.tif"
ROI_BOUNDS = {"y0": 36, "y1": 180, "x0": 44, "x1": 188}
FLASH_BOUNDS = {"t0": 6400, "t1": 9901, "y0": 48, "y1": 176, "x0": 52, "x1": 180, "stride": 1}
EXEMPLAR_RC = (92, 99)


def launch_gui(movie_path: Path):
    import napari
    from napari_cellstream.spectral_analyzer import SpectralWidget

    use_gpu = bool(torch.cuda.is_available())
    viewer = napari.Viewer()
    sw = SpectralWidget(viewer, use_gpu=use_gpu)
    viewer.window.add_dock_widget(sw, area="right", name="cellstream")
    lyr = sw.load_lazy_stream(str(movie_path))
    lyr.contrast_limits = (175.0, 295.0)
    print(
        f"Loaded lazily: {movie_path.name} shape={lyr.data.shape} | "
        f"Shift+Click pixel ({EXEMPLAR_RC[0]}, {EXEMPLAR_RC[1]}), toggle High-Pass Detrend + STFT (mHz), "
        f"or open Long Movie -> Wave Navigator Scout."
    )
    napari.run()


def _patch_summary_trace(
    freq_tyx: np.ndarray,
    amp_tyx: np.ndarray,
    z_tyx: np.ndarray,
    rc: tuple,
    radius: int = 3,
    z_min: float = 3.0,
) -> tuple:
    T_out, H, W = freq_tyx.shape
    r0 = max(0, rc[0] - radius)
    r1 = min(H, rc[0] + radius + 1)
    c0 = max(0, rc[1] - radius)
    c1 = min(W, rc[1] + radius + 1)
    f_sub = freq_tyx[:, r0:r1, c0:c1]
    a_sub = amp_tyx[:, r0:r1, c0:c1]
    z_sub = z_tyx[:, r0:r1, c0:c1]

    f_raw = np.full(T_out, np.nan, dtype=np.float64)
    a_mean = np.zeros(T_out, dtype=np.float64)
    z_mean = np.zeros(T_out, dtype=np.float64)
    for t in range(T_out):
        z_t = z_sub[t]
        a_t = a_sub[t]
        f_t = f_sub[t]
        mask = np.isfinite(f_t) & (z_t >= z_min) & (f_t >= 10.0) & (f_t <= 62.0)
        z_mean[t] = float(np.nanmax(z_t)) if np.any(np.isfinite(z_t)) else 0.0
        a_mean[t] = float(np.nanmean(a_t[mask])) if np.any(mask) else float(np.nanmean(a_t))
        if np.any(mask):
            f_raw[t] = float(np.nanmedian(f_t[mask]))
    return f_raw, a_mean, z_mean


def run_headless_analysis(movie_path: Path, out_root: Path):
    out_csv_dir = out_root / "python_run"
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = bool(torch.cuda.is_available())
    device = torch.device("cuda" if use_gpu else "cpu")

    if not movie_path.exists():
        from prepare_tutorial_04_data import prepare_tutorial_04_dataset

        prepare_tutorial_04_dataset(output_path=movie_path)

    lazy = LazyMovieStream(movie_path, z_policy="max", cache_max_frames=96)
    try:
        T, C, H, W = lazy.shape
        dt_s = float(lazy.metadata.dt_s or 8.0)
        fs_hz = 1.0 / dt_s
        t_h = (np.arange(T, dtype=np.float64) * dt_s) / 3600.0
        print(f"[1/4] LazyMovieStream: shape={lazy.shape}, dt={dt_s:.2f}s ({t_h[-1]:.2f} h)")

        # 1. Single-pixel inspection: Raw vs High-Pass Detrended
        px_raw = lazy.read_pixel_trace(EXEMPLAR_RC[0], EXEMPLAR_RC[1])[:, 0]
        px_mc = px_raw - np.mean(px_raw)
        px_hp = px_mc - uniform_filter1d(px_mc, size=15, mode="reflect")

        freqs_full = np.fft.rfftfreq(T, d=dt_s) * 1000.0
        fft_raw = np.abs(np.fft.rfft(px_mc))
        fft_hp = np.abs(np.fft.rfft(px_hp))
        fft_raw_z = (fft_raw - fft_raw.mean()) / max(float(fft_raw.std()), 1e-9)
        fft_hp_z = (fft_hp - fft_hp.mean()) / max(float(fft_hp.std()), 1e-9)

        n_fft_px, hop_px = 128, 4
        px_stft = torch.stft(
            torch.from_numpy(px_hp.astype(np.float32)),
            n_fft=n_fft_px,
            hop_length=hop_px,
            window=torch.hann_window(n_fft_px),
            center=True,
            pad_mode="reflect",
            return_complex=True,
        ).abs().numpy()
        px_stft_freqs = np.fft.rfftfreq(n_fft_px, d=dt_s) * 1000.0
        keep_f = (px_stft_freqs >= 0.0) & (px_stft_freqs <= 62.5)
        px_stft_band = px_stft[keep_f]
        px_stft_z = (px_stft_band - px_stft_band.mean(axis=0, keepdims=True)) / np.maximum(
            px_stft_band.std(axis=0, keepdims=True), 1e-6
        )

        # 2. Wave Navigator Scout across full 22h FOV (0.5x spatial downsample)
        win_frames = max(16, int(round(360.0 / dt_s)))
        step_frames = max(2, int(round(180.0 / dt_s)))
        lo_s, hi_s = freq_mhz_to_fft_bins(10.0, 62.0, fs_hz=fs_hz, n_frames=win_frames)
        hi_s = min(win_frames // 2 + 1, max(lo_s + 1, int(hi_s or (win_frames // 2 + 1))))
        bin_f_s = torch.from_numpy((np.fft.rfftfreq(win_frames, d=dt_s)[lo_s:hi_s] * 1000.0).astype(np.float32)).to(device)
        hann_s = torch.hann_window(win_frames, dtype=torch.float32, device=device).view(win_frames, 1, 1)

        nav_amp_l, nav_freq_l, nav_z_l, nav_t_l = [], [], [], []
        for w0, w1, w_ten in lazy.stream.iter_temporal_windows(
            window_size=win_frames,
            step_size=step_frames,
            channels=[0],
            downsample_by=0.5,
            prefetch=2,
        ):
            W_n, C_n, H_n, W_x = w_ten.shape
            flat = w_ten.float().permute(1, 2, 3, 0).reshape(-1, 1, W_n)
            padded = torch.nn.functional.pad(flat, (7, 7), mode="reflect")
            hp = (flat - torch.nn.functional.avg_pool1d(padded, 15, stride=1)).reshape(C_n, H_n, W_x, W_n).permute(3, 0, 1, 2)
            w_ch = hp[:, 0].to(device=device)
            w_ch = w_ch - w_ch.mean(dim=0, keepdim=True)
            spec = torch.fft.rfft(w_ch * hann_s, dim=0).abs()
            sub = spec[lo_s:hi_s]
            p_amp, p_idx = sub.max(dim=0)
            p_freq = bin_f_s[p_idx]
            z_map = (p_amp - spec[1:].mean(dim=0)) / spec[1:].std(dim=0).clamp_min(1e-6)
            nav_amp_l.append(p_amp.cpu().numpy())
            nav_freq_l.append(p_freq.cpu().numpy())
            nav_z_l.append(z_map.cpu().numpy())
            nav_t_l.append(0.5 * (w0 + w1) * dt_s / 3600.0)

        nav_z = np.stack(nav_z_l, axis=0)
        nav_amp = np.stack(nav_amp_l, axis=0)
        nav_freq = np.stack(nav_freq_l, axis=0)
        nav_t_h = np.asarray(nav_t_l, dtype=np.float64)
        nav_heatmap = np.nanmax(nav_amp * (nav_z >= 2.8), axis=0)
        nav_area = (nav_z >= 3.3).mean(axis=(1, 2)) * 100.0
        nav_med_f = np.array(
            [np.nanmedian(nav_freq[i][nav_z[i] >= 3.3]) if np.any(nav_z[i] >= 3.3) else np.nan for i in range(len(nav_t_h))]
        )
        print(f"[2/4] Wave Navigator Scout: {len(nav_t_h)} windows, peak Z={nav_heatmap.max():.1f}")

        # 3. Extract Twin-Sisters 144x144 ROI & run full-22h GPU STFT
        roi = lazy.extract_roi(**ROI_BOUNDS)
        lo_st, hi_st = freq_mhz_to_fft_bins(10.0, 62.0, fs_hz=fs_hz, n_frames=256)
        stft_res = generate_stft_image_cellstreams(
            roi,
            n_fft=256,
            hop_length=4,
            detrend_window=15,
            freq_unit="mhz",
            min_bin=int(lo_st),
            max_bin=int(hi_st or 129),
            blocks="auto",
            use_gpu=use_gpu,
            normalize_histogram=False,
            mean_center=True,
            carrier_channel=0,
            channel_outputs={0: ["amp", "freq", "z_score"]},
            sampling={"fs": fs_hz, "N": int(roi.shape[0])},
        )
        st_amp = stft_res[0]["amp"][:, 0].numpy()
        st_freq = stft_res[0]["freq"][:, 0].numpy()
        st_z = stft_res[0]["z_score"][:, 0].numpy()
        st_dt_s = float(stft_res["_attrs"]["effective_dt_s"])
        st_t_h = (np.arange(st_amp.shape[0], dtype=np.float64) * st_dt_s) / 3600.0

        # Track Mother (<13.7 h) and both post-mitotic Sisters (>=14.2 h)
        mother_rc = (EXEMPLAR_RC[0] - ROI_BOUNDS["y0"], EXEMPLAR_RC[1] - ROI_BOUNDS["x0"])
        post_mask = st_t_h >= 14.2
        post_score = np.nanmean(st_amp[post_mask] * (st_z[post_mask] >= 3.5), axis=0)
        mid_r = post_score.shape[0] // 2
        score_a = post_score.copy()
        score_a[mid_r + 6 :] = -1.0
        sister_a_rc = tuple(int(v) for v in np.unravel_index(np.argmax(score_a), score_a.shape))
        score_b = post_score.copy()
        score_b[: max(0, mid_r - 2)] = -1.0
        sister_b_rc = tuple(int(v) for v in np.unravel_index(np.argmax(score_b), score_b.shape))

        f_m, a_m, z_m = _patch_summary_trace(st_freq, st_amp, st_z, mother_rc, radius=4, z_min=3.0)
        f_a, a_a, z_a = _patch_summary_trace(st_freq, st_amp, st_z, sister_a_rc, radius=4, z_min=3.0)
        f_b, a_b, z_b = _patch_summary_trace(st_freq, st_amp, st_z, sister_b_rc, radius=4, z_min=3.0)

        f_m_clean = clean_frequency_series_otsu(f_m, z_m, z_min=3.0)
        f_a_clean = clean_frequency_series_otsu(f_a, z_a, z_min=3.0)
        f_b_clean = clean_frequency_series_otsu(f_b, z_b, z_min=3.0)
        cls_a = classify_fm_states_and_slow_mod(f_a_clean, a_a, dt_min=st_dt_s / 60.0)
        cls_b = classify_fm_states_and_slow_mod(f_b_clean, a_b, dt_min=st_dt_s / 60.0)

        lin_df = pd.DataFrame(
            {
                "stft_frame": np.arange(len(st_t_h)),
                "time_h": st_t_h,
                "mother_freq_mhz": np.where(st_t_h <= 13.85, f_m_clean, np.nan),
                "sister_a_freq_mhz": np.where(st_t_h >= 13.75, f_a_clean, np.nan),
                "sister_b_freq_mhz": np.where(st_t_h >= 13.75, f_b_clean, np.nan),
                "sister_a_amp": a_a,
                "sister_b_amp": a_b,
                "sister_a_state": [cls_a["state_labels"][int(s)] for s in cls_a["states"]],
                "sister_b_state": [cls_b["state_labels"][int(s)] for s in cls_b["states"]],
            }
        )
        lin_csv = out_csv_dir / "twin_sisters_22h_stft_lineage.csv"
        lin_df.to_csv(lin_csv, index=False)
        print(f"[3/4] GPU STFT + Twin Lineage: T_out={len(st_t_h)}, SisterA={sister_a_rc}, SisterB={sister_b_rc} -> {lin_csv.name}")

        # 4. Post-mitotic GPU CWT (beta=12) sawtooth flashes (full dt=8s Nyquist 62.5 mHz + HP detrend)
        flash_roi = lazy.extract_roi(
            t_start=FLASH_BOUNDS["t0"],
            t_end=FLASH_BOUNDS["t1"],
            t_stride=1,
            y0=FLASH_BOUNDS["y0"],
            y1=FLASH_BOUNDS["y1"],
            x0=FLASH_BOUNDS["x0"],
            x1=FLASH_BOUNDS["x1"],
        )
        T_fl_raw = flash_roi.shape[0]
        flat_fl = flash_roi.float().permute(1, 2, 3, 0).reshape(-1, 1, T_fl_raw)
        pad_fl = torch.nn.functional.pad(flat_fl, (7, 7), mode="reflect")
        flash_hp = (flat_fl - torch.nn.functional.avg_pool1d(pad_fl, kernel_size=15, stride=1)).reshape(1, flash_roi.shape[2], flash_roi.shape[3], T_fl_raw).permute(3, 0, 1, 2).contiguous()

        wav_cwt = ("gmw", {"gamma": 3, "beta": 12})
        T_fl_strided = int(np.ceil(T_fl_raw / float(FLASH_BOUNDS["stride"])))
        fs_cwt = fs_hz / float(FLASH_BOUNDS["stride"])
        s_min, s_max = freq_mhz_to_cwt_scales(14.0, 58.0, fs_hz=fs_cwt, n_frames=T_fl_strided, wavelet=wav_cwt, nv=16)
        cwt_res = generate_cwt_image_cellstreams(
            flash_hp,
            min_scale=s_min,
            max_scale=s_max,
            temporal_stride=FLASH_BOUNDS["stride"],
            freq_unit="mhz",
            blocks="auto",
            use_gpu=use_gpu,
            normalize_histogram=False,
            mean_center=True,
            carrier_channel=0,
            channel_outputs={0: ["amp", "freq", "z_score"]},
            sampling={"fs": fs_hz, "N": int(flash_hp.shape[0])},
            wavelet=wav_cwt,
            nv=16,
        )
        cw_amp = cwt_res[0]["amp"][:, 0].numpy()
        cw_freq = cwt_res[0]["freq"][:, 0].numpy()
        cw_z = cwt_res[0]["z_score"][:, 0].numpy()
        cwt_dt_s = dt_s * float(FLASH_BOUNDS["stride"])
        cwt_t_h = (FLASH_BOUNDS["t0"] * dt_s + np.arange(cw_amp.shape[0], dtype=np.float64) * cwt_dt_s) / 3600.0

        amp_thr_fl = float(np.percentile(cw_amp, 78.0))
        act_mask = (cw_z >= 2.8) & (cw_amp >= amp_thr_fl) & (cw_freq >= 14.0) & (cw_freq <= 58.0)
        mean_fl_amp = np.array([np.nanmean(cw_amp[i][act_mask[i]]) if np.any(act_mask[i]) else np.nanmean(cw_amp[i]) for i in range(len(cwt_t_h))])
        med_fl_freq = np.array([np.nanmedian(cw_freq[i][act_mask[i]]) if np.any(act_mask[i]) else np.nan for i in range(len(cwt_t_h))])
        fl_frac = act_mask.mean(axis=(1, 2)) * 100.0
        fl_df = pd.DataFrame(
            {
                "cwt_frame": np.arange(len(cwt_t_h)),
                "time_h": cwt_t_h,
                "active_area_pct": fl_frac,
                "mean_flash_amp": mean_fl_amp,
                "median_flash_freq_mhz": med_fl_freq,
            }
        )
        fl_csv = out_csv_dir / "post_mitotic_cwt_flashes.csv"
        fl_df.to_csv(fl_csv, index=False)
        print(f"[4/4] GPU CWT (beta=12) Flash Epoch: T_cwt={len(cwt_t_h)} -> {fl_csv.name}")

        # ---- Figure 1: Scout & Single-Pixel STFT Overview ----
        plt.style.use("dark_background")
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "Nimbus Sans", "DejaVu Sans"]

        fig1, axs1 = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)
        ax = axs1[0, 0]
        ax.plot(t_h, px_mc, color="#94a3b8", alpha=0.45, lw=0.7, label="Mean-centered raw")
        ax.plot(t_h, px_hp, color="#38bdf8", alpha=0.90, lw=0.85, label="High-pass detrended (Win=15)")
        ax.axvline(13.8, color="#f472b6", ls="--", lw=1.3, label="Mitotic cleavage (~13.8 h)")
        ax.set_title(f"Pixel ({EXEMPLAR_RC[0]}, {EXEMPLAR_RC[1]}): Raw Drift vs. High-Pass Detrend")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)

        # Inset FFT comparing raw vs detrended
        ax_in = ax.inset_axes([0.55, 0.56, 0.42, 0.38])
        m_fft = (freqs_full >= 0.0) & (freqs_full <= 62.5)
        ax_in.plot(freqs_full[m_fft], uniform_filter1d(fft_raw_z[m_fft], 15), color="#94a3b8", lw=1.0, alpha=0.8, label="Raw")
        ax_in.plot(freqs_full[m_fft], uniform_filter1d(fft_hp_z[m_fft], 15), color="#fbbf24", lw=1.4, label="HP")
        ax_in.set_title("FFT (0-62.5 mHz)", fontsize=8.5, pad=3)
        ax_in.set_xlabel("mHz", fontsize=7.5, labelpad=1)
        ax_in.tick_params(labelsize=7.0, pad=1)
        ax_in.legend(fontsize=7, loc="upper right")

        ax = axs1[0, 1]
        ax.imshow(
            px_stft_z,
            aspect="auto",
            origin="lower",
            cmap="turbo",
            extent=[t_h[0], t_h[-1], float(px_stft_freqs[keep_f][0]), float(px_stft_freqs[keep_f][-1])],
            vmin=-0.5,
            vmax=3.2,
        )
        ax.axvline(13.8, color="#ffffff", ls="--", lw=1.2)
        ax.set_title("Pixel 22-Hour STFT Spectrogram (Sawtooth Flashes 14-22 h)")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Frequency (mHz)")

        ax = axs1[1, 0]
        im_hm = ax.imshow(nav_heatmap, cmap="inferno", extent=[0, W, H, 0], vmin=0.0, vmax=float(np.percentile(nav_heatmap, 99.6)))
        rx0, rx1, ry0, ry1 = ROI_BOUNDS["x0"], ROI_BOUNDS["x1"], ROI_BOUNDS["y0"], ROI_BOUNDS["y1"]
        rect = plt.Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, fill=False, edgecolor="#38bdf8", lw=2.0, ls="-", label="Twin-Sisters ROI")
        ax.add_patch(rect)
        ax.scatter([ROI_BOUNDS["x0"] + sister_a_rc[1]], [ROI_BOUNDS["y0"] + sister_a_rc[0]], c="#34d399", s=70, marker="o", label="Sister A")
        ax.scatter([ROI_BOUNDS["x0"] + sister_b_rc[1]], [ROI_BOUNDS["y0"] + sister_b_rc[0]], c="#fb7185", s=70, marker="^", label="Sister B")
        fig1.colorbar(im_hm, ax=ax, label="Wave Scout Amplitude Score (a.u.)")
        ax.set_title("Wave Navigator Scout: Field-Wide Oscillatory Heatmap")
        ax.set_xlabel("X (px)")
        ax.set_ylabel("Y (px)")
        ax.legend(loc="lower right", fontsize=8.5)

        ax = axs1[1, 1]
        l1 = ax.plot(nav_t_h, nav_area, color="#34d399", lw=1.6, label="Active Area (% FOV)")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Oscillating Fraction (%)", color="#34d399")
        ax.axvline(13.8, color="#f472b6", ls="--", lw=1.3)
        ax2 = ax.twinx()
        l2 = ax2.plot(nav_t_h, uniform_filter1d(np.nan_to_num(nav_med_f, nan=38.0), 3), color="#fbbf24", lw=1.5, label="Median FM (mHz)")
        ax2.set_ylabel("Median Carrier Frequency (mHz)", color="#fbbf24")
        ax2.set_ylim(20.0, 56.0)
        lines = l1 + l2
        ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.5)
        ax.set_title("Global Wave Activity & Frequency Trajectory (0-22 h)")

        ov_png = out_root / "tutorial_04_scout_and_stft_overview.png"
        fig1.savefig(ov_png, dpi=160)
        plt.close(fig1)

        # ---- Figure 2: Twin-Sisters STFT Lineage & Post-Mitotic CWT Flashes ----
        fig2, axs2 = plt.subplots(2, 2, figsize=(15.5, 9.6), constrained_layout=True)

        # Panel A: Triptych of STFT spatial snapshots (Pre-mitosis, Cleavage, Twin Sisters)
        ax = axs2[0, 0]
        idx_pre = int(np.argmin(np.abs(st_t_h - 6.0)))
        idx_div = int(np.argmin(np.abs(st_t_h - 13.8)))
        idx_tw = int(np.argmin(np.abs(st_t_h - 16.5)))

        def _panel_map(ti):
            f = st_freq[ti]
            z = st_z[ti]
            return np.where(z >= 3.2, f, np.nan)

        trip = np.concatenate([_panel_map(idx_pre), _panel_map(idx_div), _panel_map(idx_tw)], axis=1)
        im_tr = ax.imshow(trip, cmap="turbo", vmin=20.0, vmax=52.0)
        fig2.colorbar(im_tr, ax=ax, label="Dominant FM (mHz)")
        rw = ROI_BOUNDS["x1"] - ROI_BOUNDS["x0"]
        ax.text(0.5 * rw, 12, "Interphase (6.0 h)", color="white", ha="center", fontweight="bold", fontsize=9.5)
        ax.text(1.5 * rw, 12, "NEBD (13.8 h)", color="#f472b6", ha="center", fontweight="bold", fontsize=9.5)
        ax.text(2.5 * rw, 12, "Twins (16.5 h)", color="#34d399", ha="center", fontweight="bold", fontsize=9.5)
        ax.set_title("GPU STFT Frequency Maps Across Division")
        ax.axis("off")

        ax = axs2[0, 1]
        ax.plot(st_t_h, lin_df["mother_freq_mhz"], color="#38bdf8", lw=1.6, label="Mother (0-13.8 h)")
        ax.plot(st_t_h, lin_df["sister_a_freq_mhz"], color="#34d399", lw=1.5, label="Sister A (13.8-22 h)")
        ax.plot(st_t_h, lin_df["sister_b_freq_mhz"], color="#fb7185", lw=1.5, label="Sister B (13.8-22 h)")
        ax.axvline(13.8, color="#f472b6", ls="--", lw=1.3, label="Cleavage")
        ax.set_ylim(18.0, 56.0)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Otsu-Cleaned FM (mHz)")
        ax.set_title("22-Hour Mother -> Twin-Daughter FM Inheritance & Sawtooth Trains")
        ax.legend(loc="lower left", fontsize=8.5, ncol=2)

        ax = axs2[1, 0]
        p1 = ax.plot(cwt_t_h, fl_df["mean_flash_amp"], color="#fbbf24", lw=1.3, label="CWT Flash Amplitude (beta=12)")
        ax.set_xlabel("Post-Mitotic Time (h)")
        ax.set_ylabel("Mean Flash CWT Amp", color="#fbbf24")
        ax_f = ax.twinx()
        p2 = ax_f.plot(cwt_t_h, fl_df["median_flash_freq_mhz"], color="#fb7185", lw=1.1, alpha=0.88, label="Flash Frequency (mHz)")
        ax_f.set_ylabel("Frequency (mHz)", color="#fb7185")
        ax_f.set_ylim(16.0, 58.0)
        ax.legend(p1 + p2, [p.get_label() for p in p1 + p2], loc="upper right", fontsize=8.5)
        ax.set_title("GPU CWT (beta=12): Sawtooth Flash Amplitudes & Frequency Swings")

        ax = axs2[1, 1]
        valid_fl = np.isfinite(fl_df["mean_flash_amp"]) & np.isfinite(fl_df["median_flash_freq_mhz"])
        sc = ax.scatter(
            fl_df.loc[valid_fl, "mean_flash_amp"],
            fl_df.loc[valid_fl, "median_flash_freq_mhz"],
            c=fl_df.loc[valid_fl, "time_h"],
            cmap="plasma",
            s=12,
            alpha=0.85,
        )
        fig2.colorbar(sc, ax=ax, label="Time (h)")
        ax.set_xlabel("Post-Mitotic CWT Amplitude (a.u.)")
        ax.set_ylabel("Instantaneous FM Frequency (mHz)")
        ax.set_title("Sawtooth Flash Limit-Cycle Excursion (50 <-> 22 mHz)")

        lin_png = out_root / "tutorial_04_22h_fm_lineage_and_cwt_flashes.png"
        fig2.savefig(lin_png, dpi=160)
        plt.close(fig2)
        print(f"Saved figures -> {ov_png} & {lin_png}")
    finally:
        lazy.close()


def main():
    parser = argparse.ArgumentParser(description="Tutorial 04 22-hour FM streaming, STFT & CWT analysis")
    parser.add_argument("--movie", type=Path, default=DEFAULT_MOVIE)
    parser.add_argument("--output-dir", type=Path, default=TUTORIAL_DIR / "outputs")
    parser.add_argument("--gui", action="store_true", help="Launch napari-cellstream GUI pre-loaded lazily")
    args = parser.parse_args()

    if args.gui:
        if not args.movie.exists():
            from prepare_tutorial_04_data import prepare_tutorial_04_dataset

            prepare_tutorial_04_dataset(output_path=args.movie)
        launch_gui(args.movie)
    else:
        run_headless_analysis(args.movie, args.output_dir)


if __name__ == "__main__":
    main()
