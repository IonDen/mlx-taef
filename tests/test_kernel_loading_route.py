"""Every `KERNELS` entry loads through `get_or_convert` and `Taef.from_kernel`, checked offline.

The source files are synthetic. Their tensors, and the parameters expected after loading, come from
the layer tables below, written from the upstream models (`tests/_third_party/taesd.py` and
`taehv.py`). The repositories, revisions and digests are the ones the Hugging Face Hub shows for the
published files. Nothing here is read from the package's own kernels or builders: a mistake in one
of them would otherwise change the expectation too.
"""

import re
import textwrap
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from safetensors.numpy import load_file, save_file

import mlx_taef.variants
from mlx_taef import Taef, download
from mlx_taef.kernels import KERNELS

ROLES = ("decoder", "encoder")

# (tensor name inside a layer upstream, the same tensor in MLX, NCHW shape)
Tensor = tuple[str, str, tuple[int, ...]]


def _conv(n_in: int, n_out: int) -> list[Tensor]:
    return [("weight", "weight", (n_out, n_in, 3, 3)), ("bias", "bias", (n_out,))]


def _conv_no_bias(n_in: int, n_out: int) -> list[Tensor]:
    return [("weight", "weight", (n_out, n_in, 3, 3))]


def _time_conv(n_in: int, n_out: int) -> list[Tensor]:
    return [("conv.weight", "conv.weight", (n_out, n_in, 1, 1))]


def _three_convs(n_in: int, n: int) -> list[Tensor]:
    return [
        ("conv.0.weight", "conv.layers.0.weight", (n, n_in, 3, 3)),
        ("conv.0.bias", "conv.layers.0.bias", (n,)),
        ("conv.2.weight", "conv.layers.2.weight", (n, n, 3, 3)),
        ("conv.2.bias", "conv.layers.2.bias", (n,)),
        ("conv.4.weight", "conv.layers.4.weight", (n, n, 3, 3)),
        ("conv.4.bias", "conv.layers.4.bias", (n,)),
    ]


BLOCK = _three_convs(64, 64)
GN_BLOCK = [
    *BLOCK,
    ("pool.0.weight", "pool.layers.0.weight", (256, 64, 1, 1)),
    ("pool.1.weight", "pool.layers.1.weight", (256,)),
    ("pool.1.bias", "pool.layers.1.bias", (256,)),
    ("pool.3.weight", "pool.layers.3.weight", (64, 256, 1, 1)),
]


def _mem_block(n: int) -> list[Tensor]:
    # The first conv also takes the previous frame, so it has twice the input channels.
    return _three_convs(2 * n, n)


# Each table maps the layer's position in the upstream `nn.Sequential` to its tensors. Positions
# without tensors (activations, upsampling, the decoder's clamp) are left out.
Layers = dict[int, list[Tensor]]


def _taesd(channels: int, mid_block: list[Tensor]) -> dict[str, Layers]:
    return {
        "decoder": {
            1: _conv(channels, 64),
            3: mid_block,
            4: mid_block,
            5: mid_block,
            7: _conv_no_bias(64, 64),
            8: BLOCK,
            9: BLOCK,
            10: BLOCK,
            12: _conv_no_bias(64, 64),
            13: BLOCK,
            14: BLOCK,
            15: BLOCK,
            17: _conv_no_bias(64, 64),
            18: BLOCK,
            19: _conv(64, 3),
        },
        "encoder": {
            0: _conv(3, 64),
            1: BLOCK,
            2: _conv_no_bias(64, 64),
            3: BLOCK,
            4: BLOCK,
            5: BLOCK,
            6: _conv_no_bias(64, 64),
            7: BLOCK,
            8: BLOCK,
            9: BLOCK,
            10: _conv_no_bias(64, 64),
            11: mid_block,
            12: mid_block,
            13: mid_block,
            14: _conv(64, channels),
        },
    }


TAEW21: dict[str, Layers] = {
    "decoder": {
        1: _conv(16, 256),
        3: _mem_block(256),
        4: _mem_block(256),
        5: _mem_block(256),
        7: _time_conv(256, 256),
        8: _conv_no_bias(256, 128),
        9: _mem_block(128),
        10: _mem_block(128),
        11: _mem_block(128),
        13: _time_conv(128, 256),
        14: _conv_no_bias(128, 64),
        15: _mem_block(64),
        16: _mem_block(64),
        17: _mem_block(64),
        19: _time_conv(64, 128),
        20: _conv_no_bias(64, 64),
        22: _conv(64, 3),
    },
    "encoder": {
        0: _conv(3, 64),
        2: _time_conv(128, 64),
        3: _conv_no_bias(64, 64),
        4: _mem_block(64),
        5: _mem_block(64),
        6: _mem_block(64),
        7: _time_conv(128, 64),
        8: _conv_no_bias(64, 64),
        9: _mem_block(64),
        10: _mem_block(64),
        11: _mem_block(64),
        12: _time_conv(64, 64),
        13: _conv_no_bias(64, 64),
        14: _mem_block(64),
        15: _mem_block(64),
        16: _mem_block(64),
        17: _conv(64, 16),
    },
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Expected:
    """One model as published upstream."""

    repo: str
    revision: str
    layers: dict[str, Layers]
    files: dict[str, str]
    """The file that holds each role."""
    sha256: dict[str, str]
    """The digest of that file."""
    key: dict[str, str]
    """The name of a layer tensor in that file."""
    first_index: dict[str, int]
    """The position that the file's layer 0 has in the upstream `nn.Sequential`."""
    dtype: type[np.floating[Any]] = np.float32


def _two_files(name: str, *, revision: str, sha256: dict[str, str]) -> Expected:
    return Expected(
        repo=f"madebyollin/{name}",
        revision=revision,
        sha256=sha256,
        layers=_taesd(4, BLOCK),
        files={role: f"{name}_{role}.safetensors" for role in ROLES},
        key=dict.fromkeys(ROLES, "{index}.{tensor}"),
        first_index={"decoder": 0, "encoder": 0},
    )


def _diffusers(
    repo: str, filename: str, layers: dict[str, Layers], *, revision: str, sha256: str
) -> Expected:
    # Diffusers applies the clamp outside `decoder.layers`, so its decoder numbers are one lower.
    return Expected(
        repo=repo,
        revision=revision,
        sha256=dict.fromkeys(ROLES, sha256),
        layers=layers,
        files=dict.fromkeys(ROLES, filename),
        key={role: role + ".layers.{index}.{tensor}" for role in ROLES},
        first_index={"decoder": 1, "encoder": 0},
    )


TAEW21_SOURCE = Expected(
    repo="ionden/taew2.1",
    revision="2ac5ae1c3291a8607a2d6c423b9a0337cef45f2b",
    sha256=dict.fromkeys(ROLES, "04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f"),
    layers=TAEW21,
    files=dict.fromkeys(ROLES, "taew2_1.safetensors"),
    key={role: role + ".{index}.{tensor}" for role in ROLES},
    first_index={"decoder": 0, "encoder": 0},
    dtype=np.float16,
)
FLUX1_SOURCE = _diffusers(
    "madebyollin/taef1",
    "diffusion_pytorch_model.safetensors",
    _taesd(16, BLOCK),
    revision="b1b2d00e9e440cfbf3dedb34266864da86016ceb",
    sha256="47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d",
)

EXPECTED = {
    "taesd": _two_files(
        "taesd",
        revision="614f76814bbe30edbe2e627ace1c2234c81a2c0e",
        sha256={
            "decoder": "f0fb51dd10d41c26612c070fa0b52ea0215a5ff90792134b4971109dd713c019",
            "encoder": "160d90c61c3a5ce50fe2cbe6404b3429f5763772d61b38523cc37e1525b4e19f",
        },
    ),
    "taesdxl": _two_files(
        "taesdxl",
        revision="b20258aaef75ef61e659c1e0f14f251cf0ad153e",
        sha256={
            "decoder": "f6013131e7eb412ef20113f1acc2ea7d3e47e53196ca0530fa65d9b61d814b61",
            "encoder": "9f37c0b28f72ec4ca835dc7dbf05255bdf323cde8cf12a304674f106466c98ef",
        },
    ),
    "taef1": FLUX1_SOURCE,
    "taef2": _diffusers(
        "madebyollin/taef2",
        "taef2.safetensors",
        _taesd(32, GN_BLOCK),
        revision="bd244ebfe4398c84fbf312a2f1c868c676b500e3",
        sha256="701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a",
    ),
    "zimage": FLUX1_SOURCE,
    "qwen-image": TAEW21_SOURCE,
    "krea2": TAEW21_SOURCE,
}


def _write_source(expected: Expected, folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """Write the upstream files, and return the MLX parameters each role must load."""
    files: dict[str, dict[str, np.ndarray]] = {name: {} for name in expected.files.values()}
    parameters: dict[str, dict[str, np.ndarray]] = {role: {} for role in ROLES}
    seed = 0
    for role in ROLES:
        for position, tensors in expected.layers[role].items():
            for upstream, in_mlx, shape in tensors:
                seed += 1  # a new seed gives each tensor its own values
                values = np.random.default_rng(seed).standard_normal(shape, np.float32)
                values = values.astype(expected.dtype)
                key = expected.key[role].format(
                    index=position - expected.first_index[role], tensor=upstream
                )
                files[expected.files[role]][key] = values
                if values.ndim == 4:  # NCHW to NHWC
                    values = values.transpose(0, 2, 3, 1)
                parameters[role][f"layers.{position}.{in_mlx}"] = values
    for name, tensors_in_file in files.items():
        save_file(tensors_in_file, folder / name)
    return parameters


@pytest.fixture
def cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty converted-weights cache for one test, so for one kernel.

    Kernels that share a source share a cache entry: in a common directory the second one would
    load the first one's file and never convert.
    """
    root = tmp_path / "cache"
    monkeypatch.setattr(download, "CACHE_ROOT", root)
    return root


@dataclass(frozen=True, slots=True, kw_only=True)
class Hub:
    """What was asked of the stand-in for the Hugging Face Hub, in order."""

    downloads: list[tuple[str, str, str | None]] = field(default_factory=list)
    """Each (repository, filename, revision)."""
    digests: list[tuple[str, str | None]] = field(default_factory=list)
    """Each (filename, sha256) a downloaded file was to be checked against."""


def _requests_for(expected: Expected) -> Hub:
    """What loading the decoder and then the encoder must ask for."""
    return Hub(
        downloads=[(expected.repo, expected.files[role], expected.revision) for role in ROLES],
        digests=[(expected.files[role], expected.sha256[role]) for role in ROLES],
    )


@pytest.fixture
def hub(cache_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Hub:
    """Serve downloads from `tmp_path / "source"`. A synthetic file cannot have the published
    digest, so the comparison is replaced by a record of the digest it was given."""
    (tmp_path / "source").mkdir()
    asked = Hub()

    def from_source_folder(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        asked.downloads.append((repo_id, filename, revision))
        return str(tmp_path / "source" / filename)

    def record_digest(path: Path, expected: str | None) -> None:
        asked.digests.append((path.name, expected))

    monkeypatch.setattr("huggingface_hub.hf_hub_download", from_source_folder)
    monkeypatch.setattr("mlx_taef.kernels._conversion._verify_sha256", record_digest)
    return asked


def _assert_same_tensors(actual: dict[str, Any], expected: dict[str, np.ndarray]) -> None:
    assert set(actual) == set(expected)
    arrays = {k: np.array(v) for k, v in actual.items()}
    assert [k for k, v in arrays.items() if v.dtype != np.float32] == []
    assert [k for k, v in arrays.items() if not np.array_equal(v, expected[k])] == []


def test_every_kernel_has_an_expected_layout() -> None:
    # Red when a kernel is registered without a row in `EXPECTED`.
    assert set(KERNELS) == set(EXPECTED)


@pytest.mark.parametrize("name", KERNELS)
def test_kernel_loads_from_its_upstream_source(
    name: str, cache_root: Path, hub: Hub, tmp_path: Path
) -> None:
    # Red when either call builds "taesd2d" for every kernel, when "taef2" loses its GroupNorm
    # branch, when the decoder's index shift or the NHWC transpose goes, when a role is mixed up,
    # when a kernel names another repository, revision or digest, when the download ignores what
    # the kernel names, or when the model is bound to another kernel with the same weights.
    expected = EXPECTED[name]
    parameters = _write_source(expected, tmp_path / "source")
    kernel = KERNELS[name]

    paths = {role: download.get_or_convert(kernel, role=role) for role in ROLES}
    model = Taef.from_kernel(kernel, decoder_path=paths["decoder"], encoder_path=paths["encoder"])

    assert hub == _requests_for(expected)
    assert model._kernel is kernel
    for role in ROLES:
        assert paths[role].is_relative_to(cache_root)
        _assert_same_tensors(load_file(paths[role]), parameters[role])
        loaded = dict(tree_flatten(getattr(model, role).parameters()))
        _assert_same_tensors(loaded, parameters[role])


def _docstring_example() -> str:
    """The code block of the `mlx_taef.variants` docstring, without its indentation."""
    _, _, after = (mlx_taef.variants.__doc__ or "").partition("::\n")
    block = takewhile(lambda line: not line or line.startswith("    "), after.splitlines())
    return textwrap.dedent("\n".join(block)).strip()


def test_variants_docstring_example_loads_both_roles(hub: Hub, tmp_path: Path) -> None:
    # Red when the example names something that does not exist or leaves out one of the two roles.
    _write_source(EXPECTED["taef2"], tmp_path / "source")
    namespace: dict[str, Any] = {}

    exec(compile(_docstring_example(), "variants_docstring.py", "exec"), namespace)

    assert hub == _requests_for(EXPECTED["taef2"])
    model = namespace["model"]
    image = model.decode(mx.zeros((1, 1, 1, 32)))
    assert image.shape == (1, 8, 8, 3)
    assert model.encode(image).shape == (1, 1, 1, 32)


def test_the_readme_example_is_the_docstring_one() -> None:
    # Red when one of the two is edited alone, so the README shows code that no test runs.
    readme = (Path(__file__).parents[1] / "README.md").read_text()
    blocks = re.findall(r"^```python\n(.*?)^```$", readme, flags=re.DOTALL | re.MULTILINE)

    assert [b.strip() for b in blocks if "get_or_convert" in b] == [_docstring_example()]
