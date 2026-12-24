"""Conversion strategies: own the full HF->MLX conversion for a weight source.

Each strategy downloads + key-remaps the source weights, then applies the shared
NCHW->NHWC transpose + coverage-verify (introspecting the built arch module), returning the
arch-shaped MLX state dict. Divergent architectures supply a new strategy here rather than
editing shared convert internals.

The `from mlx_taef.convert import ...` calls are deferred into the methods because `convert` and
`model` import `mlx_taef.kernels._types`, which first runs `kernels/__init__`. At module level
they would close a cycle: convert -> kernels.__init__ -> flux -> _conversion -> convert, and
model -> kernels.__init__ -> flux -> _conversion -> convert -> model. Either one raises
`ImportError` (partially initialized module) when `convert` or `model` loads before `kernels`.
The package root loads `kernels` first, which avoids the error; the deferred imports keep this
module independent of that order.
"""

import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_taef.errors import ConversionError
from mlx_taef.kernels._types import Role, WeightSource


def _verify_sha256(path: Path, expected: str | None) -> None:
    """Raise ConversionError if the file at `path` doesn't match `expected` sha256 (no-op if None)."""
    if expected is None:
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ConversionError(f"sha256 mismatch for {path}: got {digest}, expected {expected}")


def _download_and_verify(source: WeightSource, filename: str, *, role: Role) -> Path:
    """Download `filename` from `source.repo`, pinned to `source.revision`.

    Then verify the role-selected digest. All strategies route downloads through here.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=source.repo, filename=filename, revision=source.revision)
    _verify_sha256(Path(path), source.sha256_for(role))
    return Path(path)


class DiffusersRemap:
    """Diffusers single-file source (FLUX.1/FLUX.2/Z-Image). Decoder keys get a +1 offset."""

    def _load_raw(self, source: WeightSource, role: Role) -> dict[str, np.ndarray]:
        """Download + key-remap the diffusers single-file source to Sequential keys."""
        from safetensors.numpy import load_file as safetensors_load_numpy

        from mlx_taef.convert import convert_diffusers_to_sequential

        if source.filename is None:
            raise ValueError(
                f"Diffusers source {source.repo!r} has no filename"
            )  # pragma: no cover
        path = _download_and_verify(source, source.filename, role=role)
        full_sd = safetensors_load_numpy(str(path))
        return convert_diffusers_to_sequential(full_sd, role=role)

    def convert(
        self, source: WeightSource, arch_module: object, *, role: Role
    ) -> dict[str, mx.array]:
        """Convert the diffusers source for `role` into the arch-shaped MLX state dict."""
        from mlx_taef.convert import _build_mlx_state_dict, _flatten_module_param_shapes

        raw = self._load_raw(source, role)
        expected = _flatten_module_param_shapes(arch_module)
        return _build_mlx_state_dict(raw, expected_shapes=expected)


class UpstreamTwoFile:
    """Upstream two-file source (TAESD/TAESDXL): separate decoder/encoder safetensors."""

    def _load_raw(self, source: WeightSource, role: Role) -> dict[str, np.ndarray]:
        """Download the upstream per-role safetensors (already Sequential-keyed)."""
        from safetensors.numpy import load_file as safetensors_load_numpy

        fname = source.decoder_filename if role == "decoder" else source.encoder_filename
        if fname is None:
            raise ValueError(
                f"Upstream source {source.repo!r} has no {role} filename"
            )  # pragma: no cover
        path = _download_and_verify(source, fname, role=role)
        return safetensors_load_numpy(str(path))

    def convert(
        self, source: WeightSource, arch_module: object, *, role: Role
    ) -> dict[str, mx.array]:
        """Convert the upstream source for `role` into the arch-shaped MLX state dict."""
        from mlx_taef.convert import _build_mlx_state_dict, _flatten_module_param_shapes

        raw = self._load_raw(source, role)
        expected = _flatten_module_param_shapes(arch_module)
        return _build_mlx_state_dict(raw, expected_shapes=expected)


class TaehvCombined:
    """Combined single-file taew2.1 source: one .safetensors holds both encoder + decoder.

    The MLX `TaehvDecoder`/`TaehvEncoder` are `nn.Sequential` subclasses whose params key as
    `layers.N...` — exactly what `_sequential_key_to_mlx` produces. So conversion is just: keep
    this role's keys, strip the `decoder.`/`encoder.` prefix, cast fp16->fp32 (the canonical
    weights are fp16; parity runs fp32 and MLX would silently upcast fp16 weights anyway), then
    reuse the shared `_build_mlx_state_dict` (NCHW->NHWC conv transpose + strict coverage-verify).
    """

    @staticmethod
    def _select_role(full_sd: dict[str, np.ndarray], role: Role) -> dict[str, np.ndarray]:
        """Keep `role`'s tensors, strip the role prefix, cast fp16->fp32 (Sequential-style keys)."""
        prefix = f"{role}."
        return {
            key[len(prefix) :]: arr.astype(np.float32)
            for key, arr in full_sd.items()
            if key.startswith(prefix)
        }

    def _load_raw(self, source: WeightSource, role: Role) -> dict[str, np.ndarray]:
        """Download the combined safetensors and select this role's tensors."""
        from safetensors.numpy import load_file as safetensors_load_numpy

        if source.filename is None:
            raise ValueError(
                f"Combined taehv source {source.repo!r} has no filename"
            )  # pragma: no cover
        path = _download_and_verify(source, source.filename, role=role)
        return self._select_role(safetensors_load_numpy(str(path)), role)

    def convert(
        self, source: WeightSource, arch_module: object, *, role: Role
    ) -> dict[str, mx.array]:
        """Convert the combined taehv source for `role` into the arch-shaped MLX state dict."""
        from mlx_taef.convert import _build_mlx_state_dict, _flatten_module_param_shapes

        raw = self._load_raw(source, role)
        expected = _flatten_module_param_shapes(arch_module)
        return _build_mlx_state_dict(raw, expected_shapes=expected)
