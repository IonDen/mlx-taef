"""Back-compat shim tests: legacy `mlx_taef.variants` surface derived from kernels."""

import dataclasses
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

import mlx_taef
import mlx_taef.variants as v
from mlx_taef import _memory_caps, errors, kernels
from mlx_taef.kernels import _types, get_kernel

# What each warning tells the caller to use, after "use ".
REPLACEMENTS = {
    "TAESD_CONFIG": 'mlx_taef.kernels.KERNELS["taesd"] instead. It is a ModelKernel. To load it, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.',
    "TAESDXL_CONFIG": 'mlx_taef.kernels.KERNELS["taesdxl"] instead. It is a ModelKernel. To load it, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.',
    "TAEF1_CONFIG": 'mlx_taef.kernels.KERNELS["taef1"] instead. It is a ModelKernel. To load it, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.',
    "TAEF2_CONFIG": 'mlx_taef.kernels.KERNELS["taef2"] instead. It is a ModelKernel. To load it, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.',
    "ALL_VARIANTS": "mlx_taef.kernels.KERNELS instead. It holds more models, each a ModelKernel. To load one, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.",
    "VARIANTS": "mlx_taef.kernels.KERNELS instead. It holds more models, each a ModelKernel. To load one, call mlx_taef.download.get_or_convert, then mlx_taef.Taef.from_kernel.",
}
LEGACY_NAMES = tuple(REPLACEMENTS)

# Literal on purpose: a value read from `KERNELS` would follow a mistake in the registry.
CONFIG_FIELDS: dict[str, dict[str, Any]] = {
    "TAESD_CONFIG": {
        "name": "taesd",
        "latent_channels": 4,
        "arch_variant": None,
        "key_format": "upstream",
        "hf_repo": "madebyollin/taesd",
        "hf_filename": None,
        "hf_decoder_filename": "taesd_decoder.safetensors",
        "hf_encoder_filename": "taesd_encoder.safetensors",
        "latent_magnitude": 3.0,
        "latent_shift": 0.5,
        "memory_cap_hint_gb": None,
    },
    "TAESDXL_CONFIG": {
        "name": "taesdxl",
        "latent_channels": 4,
        "arch_variant": None,
        "key_format": "upstream",
        "hf_repo": "madebyollin/taesdxl",
        "hf_filename": None,
        "hf_decoder_filename": "taesdxl_decoder.safetensors",
        "hf_encoder_filename": "taesdxl_encoder.safetensors",
        "latent_magnitude": 3.0,
        "latent_shift": 0.5,
        "memory_cap_hint_gb": None,
    },
    "TAEF1_CONFIG": {
        "name": "taef1",
        "latent_channels": 16,
        "arch_variant": None,
        "key_format": "diffusers",
        "hf_repo": "madebyollin/taef1",
        "hf_filename": "diffusion_pytorch_model.safetensors",
        "hf_decoder_filename": None,
        "hf_encoder_filename": None,
        "latent_magnitude": 3.0,
        "latent_shift": 0.5,
        "memory_cap_hint_gb": 1,
    },
    "TAEF2_CONFIG": {
        "name": "taef2",
        "latent_channels": 32,
        "arch_variant": "flux_2",
        "key_format": "diffusers",
        "hf_repo": "madebyollin/taef2",
        "hf_filename": "taef2.safetensors",
        "hf_decoder_filename": None,
        "hf_encoder_filename": None,
        "latent_magnitude": 3.0,
        "latent_shift": 0.5,
        "memory_cap_hint_gb": 2,
    },
}

# Runs `sys.argv[1]` twice. The first run loads the other libraries and lets them warn. The second
# imports mlx-taef afresh, and there a DeprecationWarning is an error.
SILENT_RUN = """
import sys
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    exec(sys.argv[1], {})
for name in [n for n in sys.modules if n.partition(".")[0] == "mlx_taef"]:
    del sys.modules[name]
warnings.simplefilter("error", DeprecationWarning)
exec(sys.argv[1], {})
"""


def _read(name: str) -> Any:
    """Read a legacy constant, expecting its deprecation warning."""
    with pytest.warns(DeprecationWarning, match=rf"\b{name}\b"):
        return getattr(v, name)


def _run_silently(code: str) -> subprocess.CompletedProcess[str]:
    """Run `code` in a new interpreter that fails on a DeprecationWarning from mlx-taef or `code`."""
    return subprocess.run(
        [sys.executable, "-c", SILENT_RUN, code],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _assert_one_deprecation(
    record: pytest.WarningsRecorder, name: str, filename: str, lineno: int
) -> None:
    assert [w.category for w in record] == [DeprecationWarning]
    message = str(record[0].message)
    assert re.search(rf"\b{name}\b", message)
    assert "removed in 1.0" in message
    assert "mlx_taef.kernels.KERNELS" in message
    assert message == (
        f"mlx_taef.variants.{name} is deprecated and will be removed in 1.0; "
        f"use {REPLACEMENTS[name]}"
    )
    assert (record[0].filename, record[0].lineno) == (filename, lineno)


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_attribute_read_warns_once_at_the_caller(name: str) -> None:
    # The read is on line 4, inside a function called on line 6: one frame off is another line.
    source = (
        f"import mlx_taef.variants as v\n\ndef read():\n    return v.{name}\n\nvalue = read()\n"
    )
    namespace: dict[str, Any] = {}
    with pytest.warns(DeprecationWarning, match=rf"\b{name}\b") as record:
        exec(compile(source, "user_script.py", "exec"), namespace)
    _assert_one_deprecation(record, name, "user_script.py", 4)
    assert namespace["value"] is _read(name)


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_from_import_warns_once_at_the_caller(name: str) -> None:
    source = f"def read():\n    from mlx_taef.variants import {name}\n    return {name}\n\nvalue = read()\n"
    namespace: dict[str, Any] = {}
    with pytest.warns(DeprecationWarning, match=rf"\b{name}\b") as record:
        exec(compile(source, "user_script.py", "exec"), namespace)
    _assert_one_deprecation(record, name, "user_script.py", 2)
    assert namespace["value"] is _read(name)


@pytest.mark.parametrize("name", LEGACY_NAMES)
def test_unexpected_legacy_read_is_an_error_in_this_suite(name: str) -> None:
    # No `pytest.warns` here on purpose: the pytest configuration must turn the read into an error.
    with pytest.raises(DeprecationWarning, match=rf"\b{name}\b"):
        getattr(v, name)


def test_other_deprecations_are_not_errors_in_this_suite() -> None:
    # Close to our own message on purpose, so a filter that matches more than ours is caught.
    notice = "otherlib.variants.THING is deprecated"
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn(notice, DeprecationWarning, stacklevel=1)
    assert [str(w.message) for w in caught] == [notice]


def test_legacy_names_stay_listed() -> None:
    assert set(LEGACY_NAMES) <= set(v.__all__)
    assert set(LEGACY_NAMES) <= set(dir(v))
    assert {"TaesdVariantConfig", "get_memory_cap_hint"} <= set(dir(v))


def test_unknown_name_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="TAEF9_CONFIG"):
        _ = v.TAEF9_CONFIG
    with pytest.raises(ImportError, match="TAEF9_CONFIG"):
        from mlx_taef.variants import TAEF9_CONFIG  # noqa: F401


def test_moved_names_are_the_same_objects_at_both_paths() -> None:
    assert _memory_caps.get_memory_cap_hint.__module__ == "mlx_taef._memory_caps"
    assert v.get_memory_cap_hint is _memory_caps.get_memory_cap_hint
    assert mlx_taef.get_memory_cap_hint is _memory_caps.get_memory_cap_hint
    assert _types.TaesdVariantConfig.__module__ == "mlx_taef.kernels._types"
    assert v.TaesdVariantConfig is _types.TaesdVariantConfig


def test_unknown_kernel_error_still_imports_but_is_not_listed() -> None:
    from mlx_taef.variants import UnknownKernelError

    assert UnknownKernelError is errors.UnknownKernelError
    assert "UnknownKernelError" not in v.__all__


def test_variant_config_is_not_a_public_kernels_name() -> None:
    assert "TaesdVariantConfig" not in kernels.__all__
    assert not hasattr(kernels, "TaesdVariantConfig")


@pytest.mark.parametrize(
    "code",
    [
        "import mlx_taef",
        "import mlx_taef.variants",
        "import mlx_taef; [getattr(mlx_taef, name) for name in mlx_taef.__all__]",
        "from mlx_taef.variants import TaesdVariantConfig, get_memory_cap_hint",
        "from mlx_taef.variants import UnknownKernelError",
        "from mlx_taef._memory_caps import get_memory_cap_hint",
        "from mlx_taef.kernels._types import TaesdVariantConfig",
        "import mlx_taef.cli, mlx_taef.convert, mlx_taef.download, mlx_taef.model",
        # The submodule is reachable from the package without its own import.
        "import mlx_taef; mlx_taef.variants.get_memory_cap_hint('taef2')",
    ],
)
def test_supported_imports_are_silent_in_a_fresh_interpreter(code: str) -> None:
    result = _run_silently(code)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_silent_run_ignores_a_library_that_warns_on_import(tmp_path: Path) -> None:
    (tmp_path / "otherlib.py").write_text(
        "import warnings\n"
        "warnings.warn('otherlib is deprecated', DeprecationWarning, stacklevel=1)\n"
        "warnings.warn('otherlib is deprecated', DeprecationWarning, stacklevel=2)\n"
    )
    result = _run_silently(f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import otherlib")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("from mlx_taef.variants import TAEF2_CONFIG", "TAEF2_CONFIG is deprecated"),
        ("import warnings; warnings.warn('old call', DeprecationWarning)", "old call"),
    ],
)
def test_silent_run_fails_on_our_warning_and_on_the_callers(code: str, message: str) -> None:
    result = _run_silently(code)
    assert result.returncode == 1
    assert "DeprecationWarning" in result.stderr
    assert message in result.stderr


def test_silent_run_fails_when_a_submodule_of_ours_warns_on_import(tmp_path: Path) -> None:
    # A stand-in package: the first run has already imported it, so only a fresh import warns again.
    package = tmp_path / "mlx_taef"
    package.mkdir()
    (package / "__init__.py").write_text("import mlx_taef.part\n")
    (package / "part.py").write_text(
        "import warnings\nwarnings.warn('part is old', DeprecationWarning, stacklevel=1)\n"
    )
    result = _run_silently(f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import mlx_taef")
    assert result.returncode == 1
    assert "DeprecationWarning: part is old" in result.stderr


@pytest.mark.parametrize("name", CONFIG_FIELDS)
def test_config_constant_keeps_every_field(name: str) -> None:
    assert dataclasses.asdict(_read(name)) == CONFIG_FIELDS[name]


def test_all_variants_is_a_tuple_of_the_constants_in_order() -> None:
    all_variants = _read("ALL_VARIANTS")
    assert type(all_variants) is tuple
    assert [c.name for c in all_variants] == ["taesd", "taesdxl", "taef1", "taef2"]
    for config, name in zip(all_variants, CONFIG_FIELDS, strict=True):
        assert config is _read(name)


def test_variants_maps_each_name_to_its_constant() -> None:
    variants = _read("VARIANTS")
    assert list(variants) == ["taesd", "taesdxl", "taef1", "taef2"]
    assert variants["taesd"] is _read("TAESD_CONFIG")
    assert variants["taesdxl"] is _read("TAESDXL_CONFIG")
    assert variants["taef1"] is _read("TAEF1_CONFIG")
    assert variants["taef2"] is _read("TAEF2_CONFIG")


def test_legacy_constants_present_and_derived_from_kernels():
    taef2 = _read("TAEF2_CONFIG")
    assert taef2.latent_channels == 32
    assert taef2.arch_variant == "flux_2"
    assert taef2.use_midblock_gn is True
    assert taef2.key_format == "diffusers"
    assert taef2.hf_repo == get_kernel("taef2").source.repo  # derived, not hardcoded
    taesd = _read("TAESD_CONFIG")
    assert taesd.key_format == "upstream"
    assert taesd.hf_decoder_filename == "taesd_decoder.safetensors"


def test_non_flux2_variants_have_no_arch_variant():
    # Guards against a MIDBLOCK_GN edit silently flipping a non-taef2 variant.
    for name in ("taesd", "taesdxl", "taef1"):
        cfg = _read(f"{name.upper()}_CONFIG")
        assert cfg.name == name
        assert cfg.arch_variant is None
        assert cfg.use_midblock_gn is False


def test_all_variants_and_dict_present():
    assert len(_read("ALL_VARIANTS")) == 4
    assert set(_read("VARIANTS")) == {"taesd", "taesdxl", "taef1", "taef2"}


def test_get_memory_cap_hint_reexported():
    assert v.get_memory_cap_hint("taef2") == 2
    assert v.get_memory_cap_hint("taesd") is None
    assert v.get_memory_cap_hint("zimage") == 1
    assert v.get_memory_cap_hint("qwen-image") == 1
    with pytest.raises(KeyError, match="unknown variant"):
        v.get_memory_cap_hint("nope")
