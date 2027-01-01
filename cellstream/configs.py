"""
cellstream.configs

Ergonomic typed configuration dataclasses (`VocoderConfig`, `LockInConfig`,
`FMSegmentConfig`) shared between direct Python API calls and `@register_stage`
declarative `.toml` schemas.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Mapping, Optional, Set, Type, TypeVar, Union

_T = TypeVar("_T", bound="_BaseConfig")

_DEPRECATED_PARAM_ALIASES: Dict[str, str] = {
    "d_channel": "carrier_channel",
    "carrier_index": "carrier_channel",
    "carrier_ch": "carrier_channel",
    "return_lock_in": "lock_in",
    "carrier_lock_outputs": "lock_in",
}


class _BaseConfig:
    """Shared serialization and TOML-schema mixin for CellStream config dataclasses."""

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dictionary copy of all configuration fields."""
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def schema_fields(cls) -> Set[str]:
        """Return the set of canonical TOML/API parameter names defined on this dataclass."""
        return {f.name for f in fields(cls)}  # type: ignore[arg-type]

    @classmethod
    def from_mapping(cls: Type[_T], data: Mapping[str, Any], *, warn_deprecated: bool = True) -> _T:
        """Construct a config instance from a mapping (e.g. a `.toml` job dict), resolving deprecated aliases."""
        allowed = cls.schema_fields()
        kw: Dict[str, Any] = {}
        for k, v in data.items():
            if k in allowed:
                kw[k] = v
            elif k in _DEPRECATED_PARAM_ALIASES and _DEPRECATED_PARAM_ALIASES[k] in allowed:
                canon = _DEPRECATED_PARAM_ALIASES[k]
                if warn_deprecated:
                    warnings.warn(
                        f"Parameter '{k}' is deprecated in {cls.__name__}; use '{canon}' instead.",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                kw.setdefault(canon, v)
        return cls(**kw)


@dataclass(frozen=False)
class VocoderConfig(_BaseConfig):
    """Configuration for 2D/3D Phase Vocoder spectral peak and CFAR SNR estimation."""

    carrier_channel: int = 0
    min_freq_mhz: float = 5.0
    max_freq_mhz: float = 100.0
    detrend_degree: int = 1
    main_lobe_exclusion_bins: int = 2
    exclude_subband_from_bg: bool = True
    subwindow_frac: float = 0.75
    demodulate_envelope: bool = False
    window_mode: str = "hann"
    harmonic_lock_max_bin_diff: int = 1
    z_policy: str = "max"
    compensate_channel_delays: bool = True
    compact: bool = False
    include_diagnostics: Optional[bool] = None


@dataclass(frozen=False)
class LockInConfig(_BaseConfig):
    """Configuration for coherent Cartesian `(X, Y)` spatial lock-in demodulation."""

    lock_in: bool = True
    phase_mode: str = "dual_phase"
    spatial_weight: str = "carrier"
    phase_offset_sec: float = 0.0
    phase_offset_rad: float = 0.0
    phase_offset_deg: float = 0.0
    lock_in_smooth_px: float = 0.0
    compensate_channel_delays: bool = True


@dataclass(frozen=False)
class FMSegmentConfig(_BaseConfig):
    """Configuration for 2D and anisotropic 3D iso-frequency FM-barcode segmentation."""

    carrier_channel: int = 0
    min_freq_mhz: Optional[float] = None
    max_freq_mhz: Optional[float] = None
    z_thresh: Union[float, str] = "auto"
    freq_cliff_mhz: Union[float, str] = "auto"
    node_bridge_px: Union[int, str] = "auto"
    min_area_px: Union[int, str] = "auto"
    max_domain_radius_px: Optional[float] = None
    min_object_radius_px: float = 0.0
    fill_holes: bool = True
    rag_merge: bool = True
    merge_harmonics: bool = True
    node_bridge_um: Union[float, str] = 1.8
    min_voxels: Union[int, str] = 20
    max_domain_radius_um: Optional[float] = 16.0
    detrend_degree: int = 1
    window_mode: str = "hann"
    register: bool = False
    z_policy: str = "max"


__all__ = [
    "FMSegmentConfig",
    "LockInConfig",
    "VocoderConfig",
]
