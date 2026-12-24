"""HF safetensors -> MLX safetensors conversion.

Zero PyTorch dependency: reads source files with `safetensors.numpy.load_file`
and writes MLX safetensors directly. Runtime users never need torch.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file as safetensors_load_numpy

if TYPE_CHECKING:
    from mlx_taef.kernels._types import Role, WeightSource

from mlx_taef.errors import ConversionError
from mlx_taef.kernels._types import TaesdVariantConfig
from mlx_taef.model import make_decoder

logger = logging.getLogger(__name__)


def convert_diffusers_to_sequential(
    sd: dict[str, Any],
    *,
    role: str,
) -> dict[str, np.ndarray]:
    """Map Diffusers-VAE keys to upstream Sequential-key format.

    Per the TAEF2 model card, the decoder gets a +1 index shift because the
    Diffusers VAE prepends one layer that the upstream Sequential decoder
    doesn't have. Encoder keys have no offset.

    Args:
        sd: source state dict with Diffusers keys like 'decoder.layers.0.weight'.
        role: 'decoder' (apply +1 offset) or 'encoder' (no offset).

    Returns:
        State dict with upstream-Sequential keys like '0.weight', '1.weight'.
        Keys not matching role-prefix are filtered out.
    """
    out: dict[str, np.ndarray] = {}
    prefix = f"{role}."
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        suffix = k[len(prefix) :]
        if suffix.startswith("layers."):
            parts = suffix.split(".")
            idx = int(parts[1])
            if role == "decoder":
                idx += 1
            new_key = f"{idx}." + ".".join(parts[2:])
        else:
            logger.debug("Skipping non-layers Diffusers key %s", k)
            continue
        out[new_key] = v
    return out


def _resolve_weight_source(config: TaesdVariantConfig) -> "WeightSource":
    """Map a legacy config back to its registered kernel's pinned WeightSource.

    A config whose (name, repo, filenames) match a registered kernel inherits that
    kernel's revision + sha256 pins; anything else (a hand-built config, or a fork
    that reuses a kernel name with a different repo) gets an ad-hoc unpinned source
    rather than being verified against another checkpoint's digests.
    """
    from mlx_taef.kernels import KERNELS
    from mlx_taef.kernels._types import WeightSource

    kernel = KERNELS.get(config.name)
    if kernel is not None and (
        kernel.source.repo == config.hf_repo
        and kernel.source.filename == config.hf_filename
        and kernel.source.decoder_filename == config.hf_decoder_filename
        and kernel.source.encoder_filename == config.hf_encoder_filename
    ):
        return kernel.source
    return WeightSource(
        repo=config.hf_repo,
        filename=config.hf_filename,
        decoder_filename=config.hf_decoder_filename,
        encoder_filename=config.hf_encoder_filename,
    )


def _load_role_state_dict(
    config: TaesdVariantConfig,
    role: str,
) -> dict[str, np.ndarray]:
    """Download and load weights for (variant, role) into a Sequential-keyed dict.

    Downloads route through the kernel system's pinned, sha-verified path, so the
    built-in configs get the same revision + digest enforcement as `from_pretrained`.
    """
    from mlx_taef.kernels._conversion import _download_and_verify

    source = _resolve_weight_source(config)
    if config.key_format == "diffusers":
        if config.hf_filename is None:
            raise ValueError(f"Diffusers variant {config.name!r} has no hf_filename")
        path = _download_and_verify(source, config.hf_filename, role=cast("Role", role))
        full_sd = safetensors_load_numpy(path)  # pragma: no cover - needs network
        return convert_diffusers_to_sequential(full_sd, role=role)  # pragma: no cover
    if config.key_format == "upstream":
        filename = config.hf_decoder_filename if role == "decoder" else config.hf_encoder_filename
        if filename is None:
            raise ValueError(f"Upstream variant {config.name!r} has no {role} filename")
        path = _download_and_verify(source, filename, role=cast("Role", role))
        return safetensors_load_numpy(path)  # pragma: no cover - needs network
    raise ValueError(f"Unknown key_format: {config.key_format!r}")


def convert_hf_decoder_to_mlx(  # pragma: no cover
    *,
    out_path: Path | str,
    config: TaesdVariantConfig,
) -> None:
    """Download upstream decoder weights, convert to MLX safetensors at `out_path`.

    Handles both upstream-Sequential and Diffusers key formats. Transposes
    Conv2d weights from NCHW to NHWC. Writes the result with MLX-flat keys
    like 'layers.0.weight', 'layers.1.weight', ...

    Args:
        out_path: where to write the MLX safetensors file.
        config: variant configuration.
    """
    sd = _load_role_state_dict(config, role="decoder")
    decoder = make_decoder(config)
    expected = _flatten_module_param_shapes(decoder)
    converted = _build_mlx_state_dict(sd, expected_shapes=expected)
    mx.save_safetensors(str(out_path), converted)


def _sequential_key_to_mlx(src_key: str) -> str:
    """Convert an upstream-Sequential key to an MLX-flat dotted key.

    MLX's `nn.Sequential` stores its children under `.layers`, so every
    integer path segment (after the first top-level layer index) must be
    wrapped as `layers.<N>` rather than a bare `<N>`.

    Examples::

        "1.weight"           -> "layers.1.weight"
        "3.conv.0.weight"    -> "layers.3.conv.layers.0.weight"
        "3.pool.1.bias"      -> "layers.3.pool.layers.1.bias"

    Args:
        src_key: upstream-Sequential key like '3.conv.0.weight'.

    Returns:
        MLX-flat dotted key like 'layers.3.conv.layers.0.weight'.
    """
    parts = src_key.split(".")
    out = ["layers", parts[0]]
    for part in parts[1:]:
        if part.isdigit():
            out.extend(["layers", part])
        else:
            out.append(part)
    return ".".join(out)


def _build_mlx_state_dict(
    sd: dict[str, np.ndarray],
    *,
    expected_shapes: dict[str, tuple[int, ...]],
) -> dict[str, mx.array]:
    """Apply NCHW->NHWC transpose for Conv weights and prefix keys with 'layers.'."""
    converted: dict[str, mx.array] = {}
    for src_key, arr in sd.items():
        dst_key = _sequential_key_to_mlx(src_key)
        if dst_key not in expected_shapes:
            # Skip keys that don't map to the MLX module structure
            # (e.g., extra Diffusers-specific keys we don't need)
            continue
        # Every supported 4-D source parameter is a Conv2d weight. Transpose NCHW
        # (out,in,kH,kW) -> MLX NHWC (out,kH,kW,in) unconditionally; shape-based detection
        # is ambiguous for the encoder's collision-shaped (out,3,3,3) convolution.
        if arr.ndim == 4:
            arr = np.transpose(arr, (0, 2, 3, 1)).copy()
        converted[dst_key] = mx.array(arr)
    _verify_conversion_coverage(converted, expected_shapes)
    return converted


def _verify_conversion_coverage(
    converted: dict[str, mx.array],
    expected_shapes: dict[str, tuple[int, ...]],
) -> None:
    """Raise if the conversion dropped an expected param or produced a wrong shape.

    Extra *source* keys are dropped silently by `_build_mlx_state_dict` (e.g.
    Diffusers-only keys the MLX module doesn't have) — that is intentional. What
    must never happen silently is the reverse: an expected model parameter that
    no source key produced (it would load at random init) or a produced
    parameter whose shape disagrees with the model (it would be accepted
    verbatim). Both yield a usable-looking but numerically wrong model.

    Args:
        converted: the MLX-keyed dict produced by the conversion loop.
        expected_shapes: dotted-key -> shape for every model parameter.

    Raises:
        ConversionError: if any expected key is missing or any shape mismatches.
    """
    missing = sorted(set(expected_shapes) - set(converted))
    mismatched = sorted(
        f"{k}: got {tuple(converted[k].shape)}, expected {expected_shapes[k]}"
        for k in converted
        if tuple(converted[k].shape) != expected_shapes[k]
    )
    if not missing and not mismatched:
        return
    parts: list[str] = []
    if missing:
        parts.append(f"missing {len(missing)} expected parameter(s): {missing}")
    if mismatched:
        parts.append(f"shape mismatch on {len(mismatched)} parameter(s): {mismatched}")
    raise ConversionError("HF->MLX conversion is incomplete — " + "; ".join(parts))


def _flatten_module_param_shapes(module: Any, prefix: str = "") -> dict[str, tuple[int, ...]]:
    """Walk module.parameters() and return a flat dict of dotted-key -> shape."""
    out: dict[str, tuple[int, ...]] = {}

    def _walk(obj: Any, p: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{p}.{k}" if p else k)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk(item, f"{p}.{i}")
        elif hasattr(obj, "shape"):
            out[p] = tuple(obj.shape)

    _walk(module.parameters(), prefix)
    return out


def convert_hf_encoder_to_mlx(  # pragma: no cover
    *,
    out_path: Path | str,
    config: TaesdVariantConfig,
) -> None:
    """Download upstream encoder weights, convert to MLX safetensors at `out_path`.

    Mirrors `convert_hf_decoder_to_mlx` but introspects via `make_encoder` so
    Conv weights are transposed against the correct shapes.

    Args:
        out_path: where to write the MLX safetensors file.
        config: variant configuration.
    """
    from mlx_taef.model import make_encoder

    sd = _load_role_state_dict(config, role="encoder")
    encoder = make_encoder(config)
    expected = _flatten_module_param_shapes(encoder)
    converted = _build_mlx_state_dict(sd, expected_shapes=expected)
    mx.save_safetensors(str(out_path), converted)


__all__ = [
    "convert_diffusers_to_sequential",
    "convert_hf_decoder_to_mlx",
    "convert_hf_encoder_to_mlx",
]
