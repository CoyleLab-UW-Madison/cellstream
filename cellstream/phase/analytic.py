"""
cellstream.phase.analytic

Analytical phase-field kinematics and Lagrangian coherent structure (FTLE)
routines for traveling signaling waves in live cells and tissues.

Biological Overview
-------------------
Given an instantaneous phase movie $\\phi(t, y, x) \\in [-\\pi, \\pi]$ (from CWT
or bandpass + Hilbert transform):
  - `phase_velocity`: Maps $\\phi$ onto the unit circle $Z = e^{i\\phi}$ so spatial
    and temporal derivatives never jump across $\\pm\\pi$ branch cuts, yielding
    local wave propagation velocity `(vx, vy)` (`pixels / frame`), wave `speed`,
    and spatial `wavenumber` $|\\nabla\\phi|$ (`radians / pixel`, where wavelength
    $\\lambda = 2\\pi / |\\nabla\\phi|$).
  - `compute_ftle`: Integrates tracer trajectories forward or backward in time to
    locate Finite-Time Lyapunov Exponent ridges:
      * **Forward FTLE (`backward=False`)** highlights repelling manifolds—wave
        pacemaker zones and initiation boundaries from which waves diverge.
      * **Backward FTLE (`backward=True`)** highlights attracting manifolds—wave
        collision fronts and termination sinks where opposing wavefronts annihilate.
  - `generate_streamlines` / `generate_phase_colored_streamlines`: Advects
    virtual tracer particles along `(vx, vy)` to visualize wave transport highways.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def phase_velocity(
    phase: torch.Tensor,
    epsilon: float = 1e-4,
    smooth_sigma: Optional[float] = None,
    device: Union[str, torch.device] = "cpu",
    row_blocks: Union[str, int] = "auto",
    disable_tqdm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute instantaneous wave velocity, speed, and spatial wavenumber from a
    phase movie `(..., T, Y, X)` using branch-cut-free complex differentiation
    on $Z = e^{i\\phi}$.

    Args:
        phase: `(T, Y, X)` (or batched `(..., T, Y, X)`) tensor of phase in radians.
        epsilon: Regularization added to $|\\nabla\\phi|^2$ near phase defects.
        smooth_sigma: Optional Gaussian smoothing sigma (in pixels) applied to $Z$
            prior to central differences.
        device: Compute device (`'cpu'`, `'cuda'`, `'mps'`).
        row_blocks: Spatial row chunk size (`'auto'` or int) to bound memory.
        disable_tqdm: Disable progress bar display.

    Returns:
        velocity: `(..., T, 2, Y, X)` tensor (`[..., t, 0] = vx`, `[..., t, 1] = vy` in pixels/frame).
        speed: `(..., T, Y, X)` tensor of wave speed $|\\mathbf{v}|$ in pixels/frame.
        wavenumber: `(..., T, Y, X)` tensor of $|\\nabla\\phi|$ in radians/pixel.
    """
    if phase.ndim < 3:
        raise ValueError("Phase must be at least 3D (T, Y, X)")
        
    original_shape = phase.shape
    T, H, W = original_shape[-3:]
    
    if phase.ndim == 3:
        phase_4d = phase.unsqueeze(0)
    else:
        N = torch.tensor(original_shape[:-3]).prod().item()
        phase_4d = phase.reshape(N, T, H, W)
        
    phase_4d = phase_4d.to(device)
    N_batch, T, H, W = phase_4d.shape
    
    velocity = torch.empty((N_batch, T, 2, H, W), dtype=phase_4d.dtype, device=device)
    speed = torch.empty((N_batch, T, H, W), dtype=phase_4d.dtype, device=device)
    wavenumber = torch.empty((N_batch, T, H, W), dtype=phase_4d.dtype, device=device)
    
    # Gaussian smoothing kernel setup
    kernel = None
    kernel_size = 3
    if smooth_sigma is not None and smooth_sigma > 0:
        kernel_size = int(6 * smooth_sigma)
        if kernel_size % 2 == 0:
            kernel_size += 1
        x = torch.arange(kernel_size, dtype=torch.float32, device=device)
        grid_x, grid_y = torch.meshgrid(x, x, indexing='ij')
        center = kernel_size // 2
        kernel = torch.exp(-((grid_x - center)**2 + (grid_y - center)**2) / (2 * smooth_sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.unsqueeze(0).unsqueeze(0).to(phase_4d.dtype)
        
    total_pad = (kernel_size // 2 + 1) if kernel is not None else 1

    if row_blocks == 'auto':
        from ..utils import get_auto_batch_size
        row_blocks = get_auto_batch_size(
            (N_batch * T * W,),
            dtype=phase_4d.dtype,
            device=device,
            bytes_per_element_multiplier=40
        )
        row_blocks = max(1, row_blocks)

    phase_t_pad = F.pad(phase_4d, (0, 0, 0, 0, 1, 1), mode='replicate')
    z_all = torch.exp(1j * phase_t_pad)

    for row_start in tqdm(range(0, H, row_blocks), desc="Analytic phase velocity", leave=False, disable=disable_tqdm):
        row_end = min(row_start + row_blocks, H)
        
        y_start = max(0, row_start - total_pad)
        y_end = min(H, row_end + total_pad)
        y_pad_top = total_pad if row_start == 0 else (total_pad - (row_start - y_start))
        y_pad_bot = total_pad if row_end == H else (total_pad - (y_end - row_end))
        
        z_slice = z_all[:, :, y_start:y_end, :]
        z_slice = F.pad(z_slice, (total_pad, total_pad, y_pad_top, y_pad_bot), mode='replicate')
        
        if kernel is not None:
            z_slice_c = z_slice.reshape(N_batch * (T+2), 1, z_slice.shape[-2], z_slice.shape[-1])
            z_real = F.conv2d(z_slice_c.real, kernel, padding=0)
            z_imag = F.conv2d(z_slice_c.imag, kernel, padding=0)
            z_slice = torch.complex(z_real, z_imag).reshape(N_batch, T+2, z_real.shape[-2], z_real.shape[-1])
        
        # Central differences
        dz_dx = (z_slice[:, 1:-1, 1:-1, 2:] - z_slice[:, 1:-1, 1:-1, :-2]) / 2.0
        dz_dy = (z_slice[:, 1:-1, 2:, 1:-1] - z_slice[:, 1:-1, :-2, 1:-1]) / 2.0
        dz_dt = (z_slice[:, 2:, 1:-1, 1:-1] - z_slice[:, :-2, 1:-1, 1:-1]) / 2.0
        
        z_center = z_slice[:, 1:-1, 1:-1, 1:-1]
        z_conj = z_center.conj()
        
        # Recover branch-cut-free phase derivatives via Im(Z* dZ) / |Z|^2 so +-pi wrap seams
        # never produce spurious 2*pi/px gradient spikes.
        R2 = (z_center * z_conj).real + 1e-8
        
        dphi_dx = (z_conj * dz_dx).imag / R2
        dphi_dy = (z_conj * dz_dy).imag / R2
        dphi_dt = (z_conj * dz_dt).imag / R2
        
        # Iso-phase wavefront velocity normal to constant-phase contours: v = -(dphi/dt) * grad(phi) / (|grad(phi)|^2 + eps)
        grad_sq = dphi_dx**2 + dphi_dy**2 + epsilon
        
        vx = -dphi_dt * dphi_dx / grad_sq
        vy = -dphi_dt * dphi_dy / grad_sq
        
        velocity[:, :, 0, row_start:row_end, :] = vx
        velocity[:, :, 1, row_start:row_end, :] = vy
        speed[:, :, row_start:row_end, :] = torch.sqrt(vx**2 + vy**2)
        wavenumber[:, :, row_start:row_end, :] = torch.sqrt(dphi_dx**2 + dphi_dy**2)
        
    velocity = velocity.reshape(original_shape[:-3] + (T, 2, H, W))
    speed = speed.reshape(original_shape[:-3] + (T, H, W))
    wavenumber = wavenumber.reshape(original_shape[:-3] + (T, H, W))
    
    return velocity, speed, wavenumber

def generate_streamlines(
    velocity: torch.Tensor, 
    num_particles: int = 20000, 
    decay: float = 0.85, 
    velocity_multiplier: float = 1.0,
    device: str = 'cpu',
    mask: Optional[torch.Tensor] = None,
    inject_rate: float = 0.05
) -> torch.Tensor:
    """
    Generate a dense `(T, Y, X)` movie of advected tracer streamlines through a
    wave velocity field `(T, 2, Y, X)` using Euler integration and exponential
    comet-tail persistence.
    
    Args:
        velocity: `(T, 2, Y, X)` tensor of phase velocity (`pixels / frame`).
        num_particles: Target number of virtual tracer particles.
        decay: Frame-to-frame persistence of comet tails in `[0.0, 1.0]`.
        velocity_multiplier: Scale factor applied to particle advection speed.
        device: `'cpu'`, `'cuda'`, or `'mps'`.
        mask: Optional `(T, Y, X)` or `(Y, X)` foreground cell/tissue mask tensor.
        inject_rate: Fraction of `num_particles` freshly injected per frame.
        
    Returns:
        `(T, Y, X)` float32 tensor of normalized streamline intensities in `[0, 1]`.
    """
    velocity = velocity.to(device)
    T, _, H, W = velocity.shape
    max_particles = num_particles * 2
    inject_per_frame = max(1, int(num_particles * inject_rate))
    
    if mask is not None:
        mask = mask.to(device)
        spatial_mask = mask.max(dim=0)[0] if mask.ndim == 3 else mask
        valid_y, valid_x = torch.where(spatial_mask > 0)
        num_valid = len(valid_y)
        if num_valid == 0:
            mask = None
            
    def spawn_particles(n: int) -> torch.Tensor:
        if mask is not None:
            idx = torch.randint(0, num_valid, (n,), device=device)
            py = valid_y[idx].float()
            px = valid_x[idx].float()
            px = px / (W - 1) * 2 - 1
            py = py / (H - 1) * 2 - 1
            px += (torch.rand(n, device=device) - 0.5) * 2 / W
            py += (torch.rand(n, device=device) - 0.5) * 2 / H
            return torch.stack([px, py], dim=1)
        else:
            return (torch.rand((n, 2), device=device, dtype=torch.float32) * 2 - 1)
            
    # Seed initial population
    particles = spawn_particles(num_particles)
    
    images = torch.zeros((T, H, W), device=device, dtype=torch.float32)
    canvas = torch.zeros((H, W), device=device, dtype=torch.float32)
    
    vel_scale = torch.tensor([2.0/(W-1), 2.0/(H-1)], device=device).view(1, 2)
    vel_scale = vel_scale * velocity_multiplier
    
    for t in range(T):
        canvas = canvas * decay
        
        n = particles.shape[0]
        if n == 0:
            # All particles died, re-seed
            particles = spawn_particles(num_particles)
            n = num_particles
        
        v_t = velocity[t:t+1]
        grid_coords = particles.view(1, 1, n, 2)
        
        v_sampled = F.grid_sample(v_t, grid_coords, mode='bilinear', padding_mode='zeros', align_corners=True)
        v_sampled = v_sampled.view(2, n).t()
        
        # Euler step
        particles = particles + v_sampled * vel_scale
        
        # Check bounds at updated position
        alive = (particles[:, 0] >= -1) & (particles[:, 0] <= 1) & \
                (particles[:, 1] >= -1) & (particles[:, 1] <= 1)
                
        if mask is not None:
            grid_coords_updated = particles.view(1, 1, n, 2)
            mask_t = mask[t:t+1] if mask.ndim == 3 else mask.unsqueeze(0)
            mask_t = mask_t.unsqueeze(0).float()
            m_sampled = F.grid_sample(mask_t, grid_coords_updated, mode='nearest', padding_mode='zeros', align_corners=True)
            alive = alive & (m_sampled.view(n) >= 0.5)
        
        # Kill dead particles (don't respawn)
        particles = particles[alive]
        
        # Rasterize surviving particles
        n_alive = particles.shape[0]
        if n_alive > 0:
            px = ((particles[:, 0] + 1) / 2 * (W - 1)).round().long()
            py = ((particles[:, 1] + 1) / 2 * (H - 1)).round().long()
            px = torch.clamp(px, 0, W - 1)
            py = torch.clamp(py, 0, H - 1)
            canvas.index_put_((py, px), torch.tensor(1.0, device=device), accumulate=True)
            canvas = torch.clamp(canvas, 0, 1.0)
        
        # Inject fresh particles
        new_particles = spawn_particles(inject_per_frame)
        particles = torch.cat([particles, new_particles], dim=0)
        
        # Cap total to prevent unbounded growth
        if particles.shape[0] > max_particles:
            particles = particles[:max_particles]
        
        images[t] = canvas
    return images

def generate_instantaneous_streamlines(
    velocity: torch.Tensor, 
    num_particles: int = 20000, 
    steps: int = 50, 
    velocity_multiplier: float = 1.0,
    device: str = 'cpu',
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Generate a `(T, Y, X)` stack of frozen-time instantaneous streamlines by
    integrating virtual tracer particles for `steps` iterations through each
    frame's static wave velocity field `(2, Y, X)`.
    
    Args:
        velocity: `(T, 2, Y, X)` phase velocity tensor (`pixels / frame`).
        num_particles: Number of tracer particles integrated per frame.
        steps: Number of Euler integration steps traced per frozen frame.
        velocity_multiplier: Step-size multiplier in pixel units.
        device: `'cpu'`, `'cuda'`, or `'mps'`.
        mask: Optional `(T, Y, X)` or `(Y, X)` foreground mask tensor.

    Returns:
        `(T, Y, X)` float32 streamline density tensor in `[0, 1]`.
    """
    velocity = velocity.to(device)
    T, _, H, W = velocity.shape
    
    if mask is not None:
        mask = mask.to(device)
        spatial_mask = mask.max(dim=0)[0] if mask.ndim == 3 else mask
        valid_y, valid_x = torch.where(spatial_mask > 0)
        num_valid = len(valid_y)
        if num_valid == 0:
            mask = None
            
    def get_particles(n: int) -> torch.Tensor:
        if mask is not None:
            idx = torch.randint(0, num_valid, (n,), device=device)
            py = valid_y[idx].float()
            px = valid_x[idx].float()
            px = px / (W - 1) * 2 - 1
            py = py / (H - 1) * 2 - 1
            px += (torch.rand(n, device=device) - 0.5) * 2 / W
            py += (torch.rand(n, device=device) - 0.5) * 2 / H
            return torch.stack([px, py], dim=1)
        else:
            return (torch.rand((n, 2), device=device, dtype=torch.float32) * 2 - 1)
            
    images = torch.zeros((T, H, W), device=device, dtype=torch.float32)
    vel_scale = torch.tensor([2.0/(W-1), 2.0/(H-1)], device=device).view(1, 2) * velocity_multiplier
    
    for t in range(T):
        canvas = torch.zeros((H, W), device=device, dtype=torch.float32)
        particles = get_particles(num_particles)
        v_t = velocity[t:t+1] # Frozen time field (1, 2, H, W)
        
        mask_t = None
        if mask is not None:
            mask_t = mask[t:t+1] if mask.ndim == 3 else mask.unsqueeze(0)
            mask_t = mask_t.unsqueeze(0).float()
            
        for step in range(steps):
            grid_coords = particles.view(1, 1, num_particles, 2)
            v_sampled = F.grid_sample(v_t, grid_coords, mode='bilinear', padding_mode='zeros', align_corners=True)
            v_sampled = v_sampled.view(2, num_particles).t()
            
            particles = particles + v_sampled * vel_scale
            
            out_of_bounds = (particles[:, 0] < -1) | (particles[:, 0] > 1) | \
                            (particles[:, 1] < -1) | (particles[:, 1] > 1)
                            
            if mask_t is not None:
                grid_coords = particles.view(1, 1, num_particles, 2)
                m_sampled = F.grid_sample(mask_t, grid_coords, mode='nearest', padding_mode='zeros', align_corners=True)
                out_of_bounds = out_of_bounds | (m_sampled.view(num_particles) < 0.5)
                
            # Respawn out-of-bounds particles inside the valid mask/field to keep streamline density uniform.
            if out_of_bounds.any():
                n_out = out_of_bounds.sum().item()
                particles[out_of_bounds] = get_particles(n_out)
                
            px = ((particles[:, 0] + 1) / 2 * (W - 1)).round().long()
            py = ((particles[:, 1] + 1) / 2 * (H - 1)).round().long()
            px = torch.clamp(px, 0, W - 1)
            py = torch.clamp(py, 0, H - 1)
            
            # Draw onto canvas
            # Using accumulate=True avoids undefined behavior on GPU with duplicate coordinates
            canvas.index_put_((py, px), torch.tensor(1.0, device=device), accumulate=True)
            
        images[t] = torch.clamp(canvas, 0, 1.0)
        
    return images

def _get_ftle_chunk_size(
    H: int,
    W: int,
    integration_time: int,
    device: Union[str, torch.device],
    safety: float = 0.5,
) -> Union[int, float]:
    """
    Compute how many output frames can be processed per GPU chunk
    based on available VRAM.

    Returns float('inf') for CPU (no chunking needed).
    """
    if str(device) == 'cpu' or not torch.cuda.is_available():
        return float('inf')

    torch.cuda.empty_cache()
    total_mem = torch.cuda.get_device_properties(0).total_memory
    free_mem = total_mem - torch.cuda.memory_allocated(0)
    usable = free_mem * safety

    bytes_per_frame = H * W * 4  # float32

    # Fixed GPU cost (independent of chunk size):
    #   grids:          (4, H, W, 2)       → 4 * H * W * 2 * 4
    #   v_sampled:      (4, 2, H, W)       → 4 * 2 * H * W * 4   (transient, same footprint)
    #   Cauchy-Green:   ~10 * (H, W) temps → 10 * H * W * 4
    #   grid_x, grid_y: (H, W) * 2        → 2 * H * W * 4
    fixed_cost = (4 * 2 + 4 * 2 + 10 + 2) * bytes_per_frame

    # Per output-frame cost:
    #   velocity slice: 2 channels per frame → 2 * bytes_per_frame
    #   ftle slice:     1 per frame          → 1 * bytes_per_frame
    per_frame_cost = 3 * bytes_per_frame

    # Overlap cost (velocity frames shared between chunks):
    overlap_cost = integration_time * 2 * bytes_per_frame

    chunk_size = int((usable - fixed_cost - overlap_cost) / per_frame_cost)
    return max(1, chunk_size)


def compute_ftle(
    velocity: torch.Tensor,
    integration_time: int = 20,
    delta: float = 1.0,
    device: str = 'cpu',
    mask: Optional[torch.Tensor] = None,
    backward: bool = False,
    chunk_size: int | str = 'auto',
    progress_bar: Any = None,
) -> torch.Tensor:
    """
    Compute the Finite-Time Lyapunov Exponent (FTLE) field (`1 / frame`) from a
    wave velocity tensor `(T, 2, Y, X)` to map organizing wave boundaries:
      - Forward FTLE (`backward=False`) highlights repelling pacemaker ridges where waves originate.
      - Backward FTLE (`backward=True`) highlights attracting collision fronts where waves annihilate.
    
    Automatically chunks the computation along the time axis when the full
    velocity tensor would exceed available GPU memory.

    Args:
        velocity: (T, 2, Y, X) tensor of velocity
        integration_time: Number of frames to integrate forward (or backward)
        delta: Perturbation size in pixels for gradient computation
        device: 'cpu' or 'cuda'
        mask: Optional (Y, X) or (T, Y, X) mask
        backward: If True, computes backward FTLE (attracting structures). If False, forward FTLE (repelling).
        chunk_size: Number of output frames per GPU chunk.
            'auto' (default) queries available VRAM and picks the largest safe chunk.
            An explicit int forces that chunk size.
            If the whole timeseries fits, the fast path is taken with zero overhead.
        progress_bar: Optional tqdm-compatible progress bar (e.g. tqdm, rich.progress, or
            napari.utils.progress). If None, a tqdm bar is created automatically.
            Pass False to disable progress reporting entirely.
        
    Returns:
        ftle: (T, Y, X) tensor of FTLE values, zero-padded for frames where integration isn't possible
    """
    T, _, H, W = velocity.shape
    
    if integration_time >= T:
        raise ValueError(f"integration_time ({integration_time}) must be less than T ({T})")
    
    # Determine chunk size
    if chunk_size == 'auto':
        chunk_size = _get_ftle_chunk_size(H, W, integration_time, device)
    
    # Determine if the full timeseries fits in one chunk (fast path)
    fits_in_one = (chunk_size >= T)
    
    if fits_in_one:
        velocity_gpu = velocity.to(device)
    
    # Output tensor lives on CPU to avoid accumulating VRAM
    ftle = torch.zeros((T, H, W), dtype=torch.float32)
    
    # Create base grid of all pixel coordinates in [-1, 1] range
    gy = torch.linspace(-1, 1, H, device=device)
    gx = torch.linspace(-1, 1, W, device=device)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing='ij')  # (H, W)
    
    # Perturbation in normalized coordinates  
    dx_norm = delta * 2.0 / (W - 1)
    dy_norm = delta * 2.0 / (H - 1)
    
    vel_scale = torch.tensor([2.0/(W-1), 2.0/(H-1)], device=device)
    if backward:
        vel_scale = -vel_scale
    
    valid_frames = list(range(integration_time, T) if backward else range(T - integration_time))
    n_frames = len(valid_frames)
    
    # Progress bar setup — accepts external tqdm/rich/napari progress, or creates one
    own_bar = False
    pbar = None
    if progress_bar is False:
        pbar = None
    elif progress_bar is not None:
        pbar = progress_bar
    else:
        direction = "Backward" if backward else "Forward"
        pbar = tqdm(total=n_frames, desc=f"FTLE ({direction})", leave=False)
        own_bar = True
    
    # Process in chunks
    for chunk_start in range(0, n_frames, chunk_size):
        chunk_t0s = valid_frames[chunk_start : chunk_start + chunk_size]
        
        if not fits_in_one:
            # Determine the velocity window needed for this chunk
            if backward:
                vel_start = min(chunk_t0s) - integration_time
                vel_end = max(chunk_t0s) + 1
            else:
                vel_start = min(chunk_t0s)
                vel_end = max(chunk_t0s) + integration_time + 1
            
            vel_chunk = velocity[vel_start:vel_end].to(device)
        
        for t0 in chunk_t0s:
            # 4 perturbed grids: +x, -x, +y, -y
            # Each is (H, W, 2) with last dim = (x, y) for grid_sample
            px_pos = torch.stack([grid_x + dx_norm, grid_y], dim=-1)  # +x
            px_neg = torch.stack([grid_x - dx_norm, grid_y], dim=-1)  # -x
            py_pos = torch.stack([grid_x, grid_y + dy_norm], dim=-1)  # +y
            py_neg = torch.stack([grid_x, grid_y - dy_norm], dim=-1)  # -y
            
            # Advect all 4 grids forward for integration_time steps
            grids = torch.stack([px_pos, px_neg, py_pos, py_neg], dim=0)  # (4, H, W, 2)
            
            for dt in range(integration_time):
                t = t0 - dt if backward else t0 + dt
                
                # Index into the correct velocity source
                if fits_in_one:
                    v_t = velocity_gpu[t:t+1]  # (1, 2, H, W)
                else:
                    v_t = vel_chunk[t - vel_start : t - vel_start + 1]  # (1, 2, H, W)
                
                # Sample velocity at all 4 grid positions
                # grid_sample expects (N, H, W, 2)
                v_sampled = F.grid_sample(v_t.expand(4, -1, -1, -1), grids, 
                                           mode='bilinear', padding_mode='border', align_corners=True)
                # v_sampled: (4, 2, H, W)
                
                # Update positions: grids[..., 0] += vx * scale_x, grids[..., 1] += vy * scale_y
                grids[..., 0] = grids[..., 0] + v_sampled[:, 0] * vel_scale[0]
                grids[..., 1] = grids[..., 1] + v_sampled[:, 1] * vel_scale[1]
                
                # Clamp to valid range
                grids = torch.clamp(grids, -1, 1)
            
            # Compute deformation gradient from final positions
            # dx/dx0 = (x_plus - x_minus) / (2 * delta)
            # But we need to convert back from normalized to pixel coords
            # F_xx = d(final_x)/d(initial_x)
            F_xx = (grids[0, :, :, 0] - grids[1, :, :, 0]) / (2 * dx_norm)
            F_xy = (grids[2, :, :, 0] - grids[3, :, :, 0]) / (2 * dy_norm)
            F_yx = (grids[0, :, :, 1] - grids[1, :, :, 1]) / (2 * dx_norm)
            F_yy = (grids[2, :, :, 1] - grids[3, :, :, 1]) / (2 * dy_norm)
            
            # Cauchy-Green tensor C = F^T F
            C_xx = F_xx**2 + F_yx**2
            C_xy = F_xx * F_xy + F_yx * F_yy
            C_yy = F_xy**2 + F_yy**2
            
            # Max eigenvalue of 2x2 symmetric matrix:
            # lambda_max = (trace + sqrt(trace^2 - 4*det)) / 2
            trace = C_xx + C_yy
            det = C_xx * C_yy - C_xy**2
            discriminant = torch.clamp(trace**2 - 4 * det, min=0)
            lambda_max = (trace + torch.sqrt(discriminant)) / 2
            lambda_max = torch.clamp(lambda_max, min=1.0)  # eigenvalue >= 1 (no contraction below identity)
            
            # FTLE = (1/T) * ln(sqrt(lambda_max)) = (1/(2T)) * ln(lambda_max)
            ftle[t0] = (torch.log(lambda_max) / (2.0 * integration_time)).cpu()
            
            if pbar is not None:
                pbar.update(1)
        
        # Free chunk memory between chunks
        if not fits_in_one:
            del vel_chunk
            torch.cuda.empty_cache()
    
    if own_bar and pbar is not None:
        pbar.close()
    
    # Apply mask if provided
    if mask is not None:
        if mask.ndim == 3:
            mask_ftle = mask
        else:
            mask_ftle = mask.unsqueeze(0).expand(T, -1, -1)
        ftle = ftle * (mask_ftle > 0).float().cpu()
    
    return ftle

def generate_phase_colored_streamlines(
    velocity: torch.Tensor,
    phase: torch.Tensor,
    num_particles: int = 20000,
    decay: float = 0.85,
    velocity_multiplier: float = 1.0,
    device: str = 'cpu',
    mask: Optional[torch.Tensor] = None,
    inject_rate: float = 0.05
) -> torch.Tensor:
    """
    Generate an RGB `(T, 3, Y, X)` movie of advected tracer streamlines colored
    by the local oscillation cycle phase `[-pi, pi]` rad mapped onto a cyclic HSV hue wheel.
    
    Args:
        velocity: `(T, 2, Y, X)` tensor of phase velocity (`pixels / frame`).
        phase: `(T, Y, X)` tensor of phase values in radians `[-pi, pi]`.
        num_particles: Target number of tracer particles.
        decay: Frame-to-frame persistence of comet tails in `[0.0, 1.0]`.
        velocity_multiplier: Scale factor applied to particle speeds.
        device: `'cpu'`, `'cuda'`, or `'mps'`.
        mask: Optional `(T, Y, X)` or `(Y, X)` foreground mask tensor.
        inject_rate: Fraction of `num_particles` injected per frame.
        
    Returns:
        `(T, 3, Y, X)` float32 RGB tensor with channel intensities in `[0, 1]`.
    """
    velocity = velocity.to(device)
    phase = phase.to(device)
    T, _, H, W = velocity.shape
    max_particles = num_particles * 2
    inject_per_frame = max(1, int(num_particles * inject_rate))
    
    if mask is not None:
        mask = mask.to(device)
        spatial_mask = mask.max(dim=0)[0] if mask.ndim == 3 else mask
        valid_y, valid_x = torch.where(spatial_mask > 0)
        num_valid = len(valid_y)
        if num_valid == 0:
            mask = None
            
    def spawn_particles(n: int) -> torch.Tensor:
        if mask is not None:
            idx = torch.randint(0, num_valid, (n,), device=device)
            py = valid_y[idx].float()
            px = valid_x[idx].float()
            px = px / (W - 1) * 2 - 1
            py = py / (H - 1) * 2 - 1
            px += (torch.rand(n, device=device) - 0.5) * 2 / W
            py += (torch.rand(n, device=device) - 0.5) * 2 / H
            return torch.stack([px, py], dim=1)
        else:
            return (torch.rand((n, 2), device=device, dtype=torch.float32) * 2 - 1)
    
    def hsv_to_rgb_fast(
        h: torch.Tensor, s: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized HSV to RGB conversion for normalized `h, s, v` in `[0, 1]`."""
        h6 = h * 6.0
        i = h6.long() % 6
        f = h6 - h6.floor()
        p = v * (1 - s)
        q = v * (1 - s * f)
        t = v * (1 - s * (1 - f))
        
        r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
        g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
        b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
        
        return r, g, b
    
    particles = spawn_particles(num_particles)
    
    images = torch.zeros((T, 3, H, W), device=device, dtype=torch.float32)
    canvas_r = torch.zeros((H, W), device=device, dtype=torch.float32)
    canvas_g = torch.zeros((H, W), device=device, dtype=torch.float32)
    canvas_b = torch.zeros((H, W), device=device, dtype=torch.float32)
    
    vel_scale = torch.tensor([2.0/(W-1), 2.0/(H-1)], device=device).view(1, 2)
    vel_scale = vel_scale * velocity_multiplier
    
    for t in range(T):
        canvas_r = canvas_r * decay
        canvas_g = canvas_g * decay
        canvas_b = canvas_b * decay
        
        n = particles.shape[0]
        if n == 0:
            particles = spawn_particles(num_particles)
            n = num_particles
        
        v_t = velocity[t:t+1]
        grid_coords = particles.view(1, 1, n, 2)
        
        v_sampled = F.grid_sample(v_t, grid_coords, mode='bilinear', padding_mode='zeros', align_corners=True)
        v_sampled = v_sampled.view(2, n).t()
        
        particles = particles + v_sampled * vel_scale
        
        alive = (particles[:, 0] >= -1) & (particles[:, 0] <= 1) & \
                (particles[:, 1] >= -1) & (particles[:, 1] <= 1)
                
        if mask is not None:
            grid_coords_updated = particles.view(1, 1, n, 2)
            mask_t = mask[t:t+1] if mask.ndim == 3 else mask.unsqueeze(0)
            mask_t = mask_t.unsqueeze(0).float()
            m_sampled = F.grid_sample(mask_t, grid_coords_updated, mode='nearest', padding_mode='zeros', align_corners=True)
            alive = alive & (m_sampled.view(n) >= 0.5)
        
        particles = particles[alive]
        
        n_alive = particles.shape[0]
        if n_alive > 0:
            # Sample the phase at each particle's position
            phase_t = phase[t:t+1].unsqueeze(0)  # (1, 1, H, W)
            gc = particles.view(1, 1, n_alive, 2)
            phase_sampled = F.grid_sample(phase_t, gc, mode='bilinear', padding_mode='border', align_corners=True)
            phase_vals = phase_sampled.view(n_alive)
            
            # Map phase [-pi, pi] to hue [0, 1]
            hue = (phase_vals + torch.pi) / (2 * torch.pi)
            hue = torch.clamp(hue, 0, 1)
            
            sat = torch.ones_like(hue)
            val = torch.ones_like(hue)
            r, g, b = hsv_to_rgb_fast(hue, sat, val)
            
            px = ((particles[:, 0] + 1) / 2 * (W - 1)).round().long()
            py = ((particles[:, 1] + 1) / 2 * (H - 1)).round().long()
            px = torch.clamp(px, 0, W - 1)
            py = torch.clamp(py, 0, H - 1)
            
            # Paint each channel with the particle's color
            canvas_r.index_put_((py, px), r, accumulate=True)
            canvas_g.index_put_((py, px), g, accumulate=True)
            canvas_b.index_put_((py, px), b, accumulate=True)
        
        new_particles = spawn_particles(inject_per_frame)
        particles = torch.cat([particles, new_particles], dim=0)
        
        if particles.shape[0] > max_particles:
            particles = particles[:max_particles]
        
        images[t, 0] = torch.clamp(canvas_r, 0, 1)
        images[t, 1] = torch.clamp(canvas_g, 0, 1)
        images[t, 2] = torch.clamp(canvas_b, 0, 1)
    
    return images
