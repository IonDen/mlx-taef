"""Compatibility module for code written before `mlx_taef.kernels`.

`TaesdVariantConfig` and `get_memory_cap_hint` are re-exported here from their current homes and
are not deprecated.

The `*_CONFIG` constants, `ALL_VARIANTS` and `VARIANTS` are deprecated: reading one emits a
`DeprecationWarning`, and they are removed in 1.0. They are built once, at import, from the taesd,
taesdxl, taef1 and taef2 entries of `mlx_taef.kernels.KERNELS`. Use `KERNELS` instead; it also
holds other models, and its entries are `ModelKernel` records.

To load a model from a `KERNELS` entry, get its converted weights and pass them to
`Taef.from_kernel`::

    from mlx_taef import Taef
    from mlx_taef.download import get_or_convert
    from mlx_taef.kernels import KERNELS

    kernel = KERNELS["taef2"]
    model = Taef.from_kernel(
        kernel,
        decoder_path=get_or_convert(kernel, role="decoder"),
        encoder_path=get_or_convert(kernel, role="encoder"),
    )

`get_or_convert` downloads and converts the weights on the first call and caches the result. Leave
out `encoder_path` if you only decode.

`make_decoder` and `make_encoder` in `mlx_taef.model`, and `convert_hf_decoder_to_mlx` and
`convert_hf_encoder_to_mlx` in `mlx_taef.convert`, take a `TaesdVariantConfig`, not a `KERNELS`
entry. They still work and are meant for custom checkpoints. They cannot build the `qwen-image` and
`krea2` networks.
"""

import warnings
from typing import TYPE_CHECKING

from mlx_taef._memory_caps import get_memory_cap_hint
from mlx_taef.errors import UnknownKernelError  # noqa: F401  (older code imports it from here)
from mlx_taef.kernels import KERNELS, ModelKernel
from mlx_taef.kernels._types import TaesdVariantConfig


def _from_kernel(k: ModelKernel) -> TaesdVariantConfig:
    is_diffusers = k.source.filename is not None
    return TaesdVariantConfig(
        name=k.name,
        latent_channels=k.latent.channels,
        arch_variant="flux_2" if k.midblock_gn else None,
        key_format="diffusers" if is_diffusers else "upstream",
        hf_repo=k.source.repo,
        hf_filename=k.source.filename,
        hf_decoder_filename=k.source.decoder_filename,
        hf_encoder_filename=k.source.encoder_filename,
        latent_magnitude=k.latent.magnitude,
        latent_shift=k.latent.shift,
        memory_cap_hint_gb=k.memory_cap_hint_gb,
    )


_VARIANTS = {name: _from_kernel(KERNELS[name]) for name in ("taesd", "taesdxl", "taef1", "taef2")}
_DEPRECATED: dict[str, object] = {
    "TAESD_CONFIG": _VARIANTS["taesd"],
    "TAESDXL_CONFIG": _VARIANTS["taesdxl"],
    "TAEF1_CONFIG": _VARIANTS["taef1"],
    "TAEF2_CONFIG": _VARIANTS["taef2"],
    "ALL_VARIANTS": tuple(_VARIANTS.values()),
    "VARIANTS": _VARIANTS,
}

if TYPE_CHECKING:
    TAESD_CONFIG: TaesdVariantConfig
    TAESDXL_CONFIG: TaesdVariantConfig
    TAEF1_CONFIG: TaesdVariantConfig
    TAEF2_CONFIG: TaesdVariantConfig
    ALL_VARIANTS: tuple[TaesdVariantConfig, ...]
    VARIANTS: dict[str, TaesdVariantConfig]
else:
    # Hidden from type checkers: a visible module `__getattr__` makes them accept any name.
    def __getattr__(name: str) -> object:
        if name not in _DEPRECATED:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = _DEPRECATED[name]
        if isinstance(value, TaesdVariantConfig):
            entry = f'KERNELS["{value.name}"]'
            note = "It is a ModelKernel. To load it"
        else:
            entry = "KERNELS"
            note = "It holds more models, each a ModelKernel. To load one"
        warnings.warn(
            f"{__name__}.{name} is deprecated and will be removed in 1.0; "
            f"use mlx_taef.kernels.{entry} instead. {note}, "
            "call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.",
            DeprecationWarning,
            stacklevel=2,
        )
        return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_DEPRECATED})


__all__ = [
    "ALL_VARIANTS",
    "TAEF1_CONFIG",
    "TAEF2_CONFIG",
    "TAESDXL_CONFIG",
    "TAESD_CONFIG",
    "VARIANTS",
    "TaesdVariantConfig",
    "get_memory_cap_hint",
]
