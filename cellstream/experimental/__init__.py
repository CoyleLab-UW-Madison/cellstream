"""
cellstream.experimental

Legacy compatibility shim for registration utilities (now in `cellstream.registration`).
"""

from ..registration import register_and_transform_image_timeseries

__all__ = [
    "register_and_transform_image_timeseries",
]
