"""mlx-taef: Tiny AutoEncoder family ported to Apple MLX."""

import logging

from mlx_taef import variants as variants  # keeps `mlx_taef.variants` reachable from the package
from mlx_taef._memory_caps import get_memory_cap_hint
from mlx_taef.api import TAEF1, TAEF2, TAESD, TAESDXL, Krea2, QwenImage, Taef, ZImage
from mlx_taef.errors import (
    ConversionError,
    MfluxNotInstalledError,
    TaefError,
    UnknownArchitectureError,
    UnknownKernelError,
    UnsupportedMfluxModelError,
)

__all__ = [
    "TAEF1",
    "TAEF2",
    "TAESD",
    "TAESDXL",
    "ConversionError",
    "Krea2",
    "MfluxNotInstalledError",
    "QwenImage",
    "Taef",
    "TaefError",
    "UnknownArchitectureError",
    "UnknownKernelError",
    "UnsupportedMfluxModelError",
    "ZImage",
    "get_memory_cap_hint",
]

logging.getLogger("mlx_taef").addHandler(logging.NullHandler())
