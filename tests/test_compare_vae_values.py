"""Tests for scripts/compare_vae_values.py: two cached VAE safetensors files, compared after bf16.

Every input is a small synthetic safetensors file in a tmp dir laid out like the Hugging Face
cache (`.../snapshots/<revision>/<path-in-repo>`); `huggingface_hub.hf_hub_download` is replaced
by a fake that serves only those files, per revision, and refuses any call that could download.
The two tests that use the real `hf_hub_download` point it at a tmp cache. Nothing here reads
the real cache or the network.
"""

import hashlib
import json
import os
import subprocess
import sys
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import mlx.core as mx
import pytest
import scripts.compare_vae_values as cv

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "compare_vae_values.py"

_REPO_A = "black-forest-labs/FLUX.2-klein-4B"
_PATH_A = "vae/diffusion_pytorch_model.safetensors"
_REPO_B = "Comfy-Org/Lens"
_PATH_B = "vae/flux2-vae.safetensors"
# mflux 0.24.0 `ModelRevisions.PINNED` (mflux/models/common/resolution/model_revisions.py): the
# commits mflux loads these two repos from.
_PIN_A = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
_PIN_B = "393618fd7db3e370509f84390b9162b8fd839a25"
_MAIN = "f" * 40
_UNPINNED_REPO = "acme/unpinned-vae"
_UNPINNED_PATH = "vae/model.safetensors"


def _write(
    root: Path, repo: str, revision: str, path_in_repo: str, tensors: dict[str, mx.array]
) -> Path:
    target = root / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / path_in_repo
    target.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(target), tensors, metadata={"format": "pt"})
    return target


def _raw_safetensors(path: Path, header: dict[str, Any], data: bytes) -> Path:
    """A safetensors file written byte by byte: 8-byte length, JSON header, data."""
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + data)
    return path


class _FakeHub:
    """Serves only the files it was given, per (repo, file, revision), and only to a
    local-files-only request. Revision None is what the cache's refs/main names."""

    def __init__(self, files: dict[tuple[str, str, str | None], Path]) -> None:
        self.files = files

    def __call__(self, repo_id: str, filename: str, **kwargs: Any) -> str:
        from huggingface_hub.errors import LocalEntryNotFoundError

        if kwargs.get("local_files_only") is not True:
            raise RuntimeError("this call could download: local_files_only is not True")
        try:
            return str(self.files[(repo_id, filename, kwargs.get("revision"))])
        except KeyError:
            raise LocalEntryNotFoundError("not in the cache") from None


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-ins for the git and hardware probes behind the evidence record."""
    import scripts.run_showcase as rs

    monkeypatch.setattr(
        rs,
        "_build_hardware_metadata",
        lambda: {
            "chip": "Apple M1 Max",
            "ram_gb": 32,
            "quantize": 4,
            "generation_dtype": "bf16",
            "taef_decode_dtype": "float32",
        },
    )
    git = {"rev-parse": "c" * 40 + "\n", "status": " M scripts/x.py\0"}
    monkeypatch.setattr(rs, "_git_stdout", lambda *args: git[args[0]])


Run = Callable[[dict[str, mx.array], dict[str, mx.array]], tuple[int, dict[str, Any]]]


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None) -> Run:
    """Both files cached at mflux's pinned revision only (as an mflux load leaves them)."""
    import huggingface_hub

    def _run(a: dict[str, mx.array], b: dict[str, mx.array]) -> tuple[int, dict[str, Any]]:
        hub = tmp_path / "hub"
        files: dict[tuple[str, str, str | None], Path] = {
            (_REPO_A, _PATH_A, _PIN_A): _write(hub, _REPO_A, _PIN_A, _PATH_A, a),
            (_REPO_B, _PATH_B, _PIN_B): _write(hub, _REPO_B, _PIN_B, _PATH_B, b),
        }
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _FakeHub(files))
        out = tmp_path / "result.json"
        code = cv.main(
            ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(out)]
        )
        return code, (json.loads(out.read_text()) if out.exists() else {})

    return _run


def _f32(values: list[float]) -> mx.array:
    return mx.array(values, dtype=mx.float32)


def _bf16(values: list[float]) -> mx.array:
    return mx.array(values, dtype=mx.float32).astype(mx.bfloat16)


# Bug: the cast to bf16 is skipped (or truncates instead of rounding to nearest even).
# 1 + 2**-12 rounds to 1.0 in bf16; 1 + 2**-8 + 2**-12 is past the halfway point and rounds up
# to 1.0078125. A truncating cast leaves the second at 1.0.
def test_f32_and_bf16_store_of_the_same_values_are_equal_after_the_cast(run: Run) -> None:
    code, result = run(
        {"w": _f32([1 + 2**-12, 2.0, -3.5, 1 + 2**-8 + 2**-12])},
        {"w": _bf16([1.0, 2.0, -3.5, 1.0078125])},
    )
    assert code == 0
    entry = result["tensors"]["w"]
    assert entry["equal_bf16"] is True
    assert entry["unequal_elements"] == 0
    assert entry["max_abs_diff_bf16"] == 0.0
    # |1.0078125 - (1 + 2**-8 + 2**-12)| = 2**-8 - 2**-12, the larger of the two rounding gaps.
    assert entry["max_abs_diff_before_cast"] == 0.003662109375
    assert result["summary"]["tensors_equal"] == 1
    assert result["summary"]["unequal_keys"] == []
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# Bug: max diff taken as max(a - b) without abs, so a negative difference reads 0; or the
# verdict says equal although a tensor differs.
def test_one_element_difference_is_counted_with_its_absolute_size(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0, 2.0, 3.0]), "v": _f32([4.0])},
        {"w": _bf16([1.5, 2.0, 3.0]), "v": _bf16([4.0])},
    )
    assert code == 0
    entry = result["tensors"]["w"]
    assert entry["equal_bf16"] is False
    assert entry["unequal_elements"] == 1
    assert entry["max_abs_diff_bf16"] == 0.5
    assert result["summary"]["tensors_compared"] == 2
    assert result["summary"]["tensors_equal"] == 1
    assert result["summary"]["unequal_keys"] == ["w"]
    assert result["summary"]["verdict"] == "values_differ"


# Bug: a header difference outranks a value difference, so differing values read as
# "equal on common keys only".
def test_values_differ_outranks_an_unclean_header(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0]), "extra.weight": _f32([5.0])},
        {"w": _bf16([2.0])},
    )
    assert code == 0
    assert result["header"]["only_in_a"] == ["extra.weight"]
    assert result["summary"]["verdict"] == "values_differ"


# Bug: a key present in one file only aborts the run or is silently dropped from the record, or
# the verdict calls the files equal although their headers differ.
def test_missing_key_is_reported_and_the_common_keys_are_still_compared(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0]), "extra.weight": _f32([5.0])},
        {"w": _bf16([1.0]), "other.bias": _bf16([6.0])},
    )
    assert code == 0
    assert result["header"]["only_in_a"] == ["extra.weight"]
    assert result["header"]["only_in_b"] == ["other.bias"]
    assert sorted(result["tensors"]) == ["w"]
    assert result["summary"]["tensors_equal"] == 1
    assert result["summary"]["verdict"] == "equal_on_common_keys_only"


# Bug: same key, different shape is compared (broadcast or crash) instead of reported and skipped.
def test_shape_mismatch_is_reported_and_left_out_of_the_value_comparison(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0, 2.0]), "s": mx.zeros((2, 3), dtype=mx.float32)},
        {"w": _bf16([1.0, 2.0]), "s": mx.zeros((3, 2), dtype=mx.bfloat16)},
    )
    assert code == 0
    assert result["header"]["shape_mismatch"] == {"s": {"a": [2, 3], "b": [3, 2]}}
    assert sorted(result["tensors"]) == ["w"]
    assert result["summary"]["verdict"] == "equal_on_common_keys_only"


# Bug: header facts (dtypes per file, __metadata__) are not in the record.
def test_header_records_dtypes_per_file_and_metadata(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0]), "n": mx.array([7], dtype=mx.int64)},
        {"w": _bf16([1.0]), "n": mx.array([7], dtype=mx.int64)},
    )
    assert code == 0
    assert result["inputs"]["a"]["dtype_counts"] == {"F32": 1, "I64": 1}
    assert result["inputs"]["b"]["dtype_counts"] == {"BF16": 1, "I64": 1}
    assert result["inputs"]["a"]["metadata"] == {"format": "pt"}
    assert result["inputs"]["b"]["metadata"] == {"format": "pt"}
    assert result["tensors"]["w"]["dtype_a"] == "F32"
    assert result["tensors"]["w"]["dtype_b"] == "BF16"
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# Bug: an integer tensor (bn.num_batches_tracked is I64 in both real files) is cast to bf16,
# where 257 and 256 collide, so a real difference reads as equal.
def test_integer_tensor_is_compared_exactly_without_the_bf16_cast(run: Run) -> None:
    code, result = run(
        {"bn.num_batches_tracked": mx.array(257, dtype=mx.int64)},
        {"bn.num_batches_tracked": mx.array(256, dtype=mx.int64)},
    )
    assert code == 0
    entry = result["tensors"]["bn.num_batches_tracked"]
    assert entry["equal_bf16"] is False
    assert entry["unequal_elements"] == 1
    assert entry["max_abs_diff_bf16"] == 1.0
    assert result["summary"]["verdict"] == "values_differ"


# Bug: a float key on one side and an integer key on the other is compared (as int, so 7.5 vs 7
# reads 0.5 or 0) instead of being reported as not comparable.
def test_float_against_integer_key_is_reported_not_comparable(run: Run) -> None:
    code, result = run(
        {"w": _f32([1.0]), "n": _f32([7.0])},
        {"w": _bf16([1.0]), "n": mx.array([7], dtype=mx.int64)},
    )
    assert code == 0
    assert result["header"]["dtype_not_comparable"] == {"n": {"a": "F32", "b": "I64"}}
    assert sorted(result["tensors"]) == ["w"]
    assert result["summary"]["verdict"] == "equal_on_common_keys_only"


# Bug: a dtype the reader has no layout for (F64) on either side reaches the reader and crashes
# the run (exit 1) instead of being reported as not comparable.
@pytest.mark.parametrize("side", ["a", "b"])
def test_f64_key_on_either_side_is_reported_not_comparable(
    side: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    import huggingface_hub

    f32 = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    f64 = {"dtype": "F64", "shape": [1], "data_offsets": [4, 12]}
    plain = {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}
    data_f32 = b"\x00\x00\x80\x3f"  # 1.0 on both sides
    data_f64 = b"\x00\x00\x00\x00\x00\x00\xf0\x3f"
    with_f64 = ({"w": f32, "d": f64}, data_f32 + data_f64)
    without = ({"w": f32, "d": plain}, data_f32 + data_f32)
    (ha, da), (hb, db) = (with_f64, without) if side == "a" else (without, with_f64)
    snap = tmp_path / "hub"
    path_a = _raw_safetensors(snap / "a" / _PATH_A, ha, da)
    path_b = _raw_safetensors(snap / "b" / _PATH_B, hb, db)
    files = {(_REPO_A, _PATH_A, _PIN_A): path_a, (_REPO_B, _PATH_B, _PIN_B): path_b}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _FakeHub(files))
    out = tmp_path / "r.json"
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(out)]
    )
    assert code == 0
    result = json.loads(out.read_text())
    expected = {"a": "F64", "b": "F32"} if side == "a" else {"a": "F32", "b": "F64"}
    assert result["header"]["dtype_not_comparable"] == {"d": expected}
    assert sorted(result["tensors"]) == ["w"]
    assert result["summary"]["verdict"] == "equal_on_common_keys_only"


# Bug: NaN at the same position counts as a difference and turns the max diff into NaN (not JSON).
def test_nan_at_the_same_position_is_equal(run: Run) -> None:
    nan = float("nan")
    code, result = run({"w": _f32([nan, 1.0])}, {"w": _bf16([nan, 1.0])})
    assert code == 0
    entry = result["tensors"]["w"]
    assert entry["equal_bf16"] is True
    assert entry["unequal_elements"] == 0
    assert entry["max_abs_diff_bf16"] == 0.0
    assert entry["max_abs_diff_before_cast"] == 0.0
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# Bug: an empty tensor crashes the max reduction (exit 1) instead of comparing as equal.
def test_empty_tensor_compares_equal(run: Run) -> None:
    code, result = run(
        {"e": mx.zeros((0, 4), dtype=mx.float32)}, {"e": mx.zeros((0, 4), dtype=mx.bfloat16)}
    )
    assert code == 0
    assert result["tensors"]["e"]["equal_bf16"] is True
    assert result["tensors"]["e"]["unequal_elements"] == 0
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# Bug: the batch-norm statistics are folded into the summary and not reported on their own.
def test_batch_norm_statistics_are_reported_individually(run: Run) -> None:
    code, result = run(
        {"bn.running_mean": _f32([0.25, -1.0]), "bn.running_var": _f32([2.0, 3.0])},
        {"bn.running_mean": _bf16([0.25, -1.0]), "bn.running_var": _bf16([2.0, 3.5])},
    )
    assert code == 0
    assert result["bn"]["bn.running_mean"]["equal_bf16"] is True
    assert result["bn"]["bn.running_var"]["equal_bf16"] is False
    assert result["bn"]["bn.running_var"]["max_abs_diff_bf16"] == 0.5
    assert result["summary"]["verdict"] == "values_differ"


# Bug: "equal" when nothing was compared. No shared key, every shared key shape-mismatched, or
# two files without tensors leave zero pairs compared; the verdict must say so and exit 3.
@pytest.mark.parametrize(
    ("a", "b"),
    [
        ({"x": _f32([1.0])}, {"y": _bf16([1.0])}),
        ({"s": mx.zeros((2, 3))}, {"s": mx.zeros((3, 2), dtype=mx.bfloat16)}),
    ],
    ids=["no-shared-keys", "all-shapes-differ"],
)
def test_nothing_compared_is_its_own_verdict_and_exit_3(
    run: Run, a: dict[str, mx.array], b: dict[str, mx.array], capsys: pytest.CaptureFixture[str]
) -> None:
    code, result = run(a, b)
    assert code == 3
    assert result["summary"]["tensors_compared"] == 0
    assert result["summary"]["verdict"] == "nothing_compared"
    assert capsys.readouterr().out.startswith("nothing_compared:")


def test_two_files_without_tensors_are_nothing_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    import huggingface_hub

    path_a = _raw_safetensors(tmp_path / "a" / _PATH_A, {"__metadata__": {"format": "pt"}}, b"")
    path_b = _raw_safetensors(tmp_path / "b" / _PATH_B, {}, b"")
    files = {(_REPO_A, _PATH_A, _PIN_A): path_a, (_REPO_B, _PATH_B, _PIN_B): path_b}
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _FakeHub(files))
    out = tmp_path / "r.json"
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(out)]
    )
    assert code == 3
    assert json.loads(out.read_text())["summary"]["verdict"] == "nothing_compared"


# Bug: the record lacks a field evidence point 3 requires, or keeps run_showcase's precision keys.
def test_record_is_complete(run: Run, tmp_path: Path) -> None:
    code, result = run({"w": _f32([1.0])}, {"w": _bf16([1.0])})
    assert code == 0
    env = result["environment"]
    import huggingface_hub

    assert env["huggingface_hub"] == huggingface_hub.__version__
    assert env["mlx"] == mx.__version__
    for key in ("mflux", "mlx-taef", "date_utc"):
        assert isinstance(env[key], str)
        assert env[key]
    assert env["hardware"] == {"chip": "Apple M1 Max", "ram_gb": 32}
    assert env["git_commit"] == "c" * 40
    assert env["git_dirty"] is True
    assert env["git_dirty_files"] == ["scripts/x.py"]
    hub = tmp_path / "hub"
    file_a = hub / f"models--{_REPO_A.replace('/', '--')}" / "snapshots" / _PIN_A / _PATH_A
    file_b = hub / f"models--{_REPO_B.replace('/', '--')}" / "snapshots" / _PIN_B / _PATH_B
    assert result["inputs"]["a"]["repo_id"] == _REPO_A
    assert result["inputs"]["a"]["path_in_repo"] == _PATH_A
    assert result["inputs"]["a"]["revision"] == _PIN_A
    assert result["inputs"]["a"]["sha256"] == hashlib.sha256(file_a.read_bytes()).hexdigest()
    assert result["inputs"]["b"]["repo_id"] == _REPO_B
    assert result["inputs"]["b"]["path_in_repo"] == _PATH_B
    assert result["inputs"]["b"]["revision"] == _PIN_B
    assert result["inputs"]["b"]["sha256"] == hashlib.sha256(file_b.read_bytes()).hexdigest()
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# --- which revision is read ----------------------------------------------------------------


def _serve(monkeypatch: pytest.MonkeyPatch, files: dict[tuple[str, str, str | None], Path]) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _FakeHub(files))


# Bug: the resolver asks for refs/main (no revision) on a repo mflux pins, so it reads main's
# bytes, not the bytes mflux loads.
def test_pinned_repo_resolves_mflux_pinned_revision_not_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = _write(tmp_path, _REPO_A, _MAIN, _PATH_A, {"w": _f32([9.0])})
    pinned = _write(tmp_path, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    _serve(monkeypatch, {(_REPO_A, _PATH_A, None): main, (_REPO_A, _PATH_A, _PIN_A): pinned})
    resolved = cv.resolve(_REPO_A, _PATH_A)
    assert resolved.path == pinned
    assert resolved.revision == _PIN_A
    assert resolved.revision_requested == _PIN_A
    assert resolved.revision_from_mflux_pin is True


# Bug: an explicit @rev is ignored in favour of the pin (or main).
def test_explicit_revision_wins_over_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = "1" * 40
    pinned = _write(tmp_path, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    chosen = _write(tmp_path, _REPO_A, other, _PATH_A, {"w": _f32([2.0])})
    _serve(monkeypatch, {(_REPO_A, _PATH_A, _PIN_A): pinned, (_REPO_A, _PATH_A, other): chosen})
    resolved = cv.resolve(_REPO_A, _PATH_A, revision=other)
    assert resolved.path == chosen
    assert resolved.revision == other
    assert resolved.revision_requested == other
    assert resolved.revision_from_mflux_pin is False


# Bug: a repo mflux does not pin gets a made-up revision instead of the cache's main.
def test_unpinned_repo_reads_the_cache_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = _write(tmp_path, _UNPINNED_REPO, _MAIN, _UNPINNED_PATH, {"w": _f32([1.0])})
    _serve(monkeypatch, {(_UNPINNED_REPO, _UNPINNED_PATH, None): main})
    resolved = cv.resolve(_UNPINNED_REPO, _UNPINNED_PATH)
    assert resolved.path == main
    assert resolved.revision == _MAIN
    assert resolved.revision_requested is None
    assert resolved.revision_from_mflux_pin is False


# Bug: the record does not say which revision was asked for, or where it came from.
def test_record_names_the_requested_revision_and_its_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    other = "2" * 40
    a = _write(tmp_path, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    b = _write(tmp_path, _REPO_B, other, _PATH_B, {"w": _bf16([1.0])})
    _serve(monkeypatch, {(_REPO_A, _PATH_A, _PIN_A): a, (_REPO_B, _PATH_B, other): b})
    out = tmp_path / "r.json"
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}@{other}", "--out", str(out)]
    )
    assert code == 0
    result = json.loads(out.read_text())
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"
    inputs = result["inputs"]
    assert inputs["a"]["revision"] == _PIN_A
    assert inputs["a"]["revision_requested"] == _PIN_A
    assert inputs["a"]["revision_from_mflux_pin"] is True
    assert inputs["b"]["revision"] == other
    assert inputs["b"]["revision_requested"] == other
    assert inputs["b"]["revision_from_mflux_pin"] is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("org/repo:vae/x.safetensors", ("org/repo", "vae/x.safetensors", None)),
        ("org/repo:vae/x.safetensors@abc123", ("org/repo", "vae/x.safetensors", "abc123")),
    ],
)
def test_spec_parses_an_optional_revision(text: str, expected: tuple[str, str, str | None]) -> None:
    assert cv._spec(text) == expected


# Bug: the resolver calls the hub without local_files_only, so a missing file is downloaded;
# or a miss exits 1 without the command that fetches it at the pinned revision.
def test_file_missing_from_the_cache_is_exit_2_naming_the_download_command(
    run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _serve(monkeypatch, {})
    out = tmp_path / "missing.json"
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(out)]
    )
    assert code == 2
    assert f"hf download {_REPO_A} {_PATH_A} --revision {_PIN_A}\n" in capsys.readouterr().err
    assert not out.exists()


def test_missing_unpinned_file_names_the_plain_download_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _serve(monkeypatch, {})
    with pytest.raises(cv.CompareInputError) as info:
        cv.resolve(_UNPINNED_REPO, _UNPINNED_PATH)
    assert str(info.value).endswith(f"hf download {_UNPINNED_REPO} {_UNPINNED_PATH}")


def test_resolver_requests_local_files_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    _serve(monkeypatch, {(_REPO_A, _PATH_A, _PIN_A): path})
    resolved = cv.resolve(_REPO_A, _PATH_A)
    assert resolved.path == path
    assert resolved.revision == _PIN_A


# Bug: a cache that mflux filled has the pinned snapshot and no refs/main, so a
# request without a revision misses it. The real hf_hub_download against such a tmp cache.
def test_real_hub_finds_an_mflux_filled_cache_without_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    import huggingface_hub.constants

    cache = tmp_path / "cache"
    file_a = _write(cache, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    file_b = _write(cache, _REPO_B, _PIN_B, _PATH_B, {"w": _bf16([1.0])})
    assert not list(cache.rglob("refs"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    out = tmp_path / "r.json"
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(out)]
    )
    assert code == 0
    result = json.loads(out.read_text())
    assert result["inputs"]["a"]["revision"] == _PIN_A
    assert result["inputs"]["b"]["revision"] == _PIN_B
    # The tmp files were read, not a real cache that happens to hold the same pins.
    assert result["inputs"]["a"]["sha256"] == hashlib.sha256(file_a.read_bytes()).hexdigest()
    assert result["inputs"]["b"]["sha256"] == hashlib.sha256(file_b.read_bytes()).hexdigest()
    assert result["summary"]["tensors_compared"] == 1
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"


# --- reading ------------------------------------------------------------------------------


# Bug: both files are loaded whole before comparing (e.g. mx.load on each, or one fh.read() of
# the file), so memory grows with the file instead of with one tensor pair. Sixty-four 256
# Ki-element tensors per file: a whole-file load holds 64 MiB (F32) + 32 MiB (BF16) before any
# temporary; one pair is 1 + 0.5 MiB plus its casts and differences (about 9 MiB measured), so
# 24 MiB separates the two. Every read through the file seam is at most the largest tensor
# (1 MiB = 262,144 F32 values); main's sha256 reads 8 MiB chunks, so this calls the comparison.
def test_large_file_is_compared_one_tensor_pair_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = 1 << 18
    a = {f"t{i:02d}": mx.full((n,), float(i), dtype=mx.float32) for i in range(64)}
    b = {key: value.astype(mx.bfloat16) for key, value in a.items()}
    path_a = _write(tmp_path, _REPO_A, _PIN_A, _PATH_A, a)
    path_b = _write(tmp_path, _REPO_B, _PIN_B, _PATH_B, b)
    del a, b
    reads: list[int] = []
    real_open = cv._open_binary

    class _Recording:
        def __init__(self, handle: Any) -> None:
            self.handle = handle

        def read(self, size: int = -1) -> bytes:
            data = bytes(self.handle.read(size))
            reads.append(len(data) if size >= 0 else -1)
            return data

        def seek(self, offset: int, whence: int = 0) -> int:
            return int(self.handle.seek(offset, whence))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            self.handle.close()

    monkeypatch.setattr(cv, "_open_binary", lambda p: _Recording(real_open(p)))
    mx.clear_cache()
    mx.reset_peak_memory()
    baseline = mx.get_active_memory()
    tracemalloc.start()
    try:
        result = cv.compare_files(path_a, path_b)
        _, python_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    growth = mx.get_peak_memory() - baseline
    assert result["summary"]["tensors_equal"] == 64
    assert result["summary"]["verdict"] == "equal_after_bf16_cast"
    assert growth < 24 * 1024 * 1024, f"peak grew {growth} bytes"
    # Python-side bytes, a read that bypasses the file seam included: one tensor's bytes plus
    # small objects (1,150,185 bytes measured), against 64 MiB for a whole-file read.
    assert python_peak < 2 * 1024 * 1024, f"Python peak {python_peak} bytes"
    assert reads.count(1_048_576) == 64  # each F32 tensor read once, from the file seam
    assert reads.count(524_288) == 64  # each BF16 tensor
    assert max(reads) <= 1_048_576
    assert min(reads) >= 0


def _pair(
    tmp_path: Path, header_a: dict[str, Any], data_a: bytes, shape_b: int = 1
) -> tuple[Path, Path]:
    good = {"w": {"dtype": "F32", "shape": [shape_b], "data_offsets": [0, 4 * shape_b]}}
    path_a = _raw_safetensors(tmp_path / "a.safetensors", header_a, data_a)
    path_b = _raw_safetensors(tmp_path / "b.safetensors", good, b"\x00\x00\x80\x3f" * shape_b)
    return path_a, path_b


# Bug: a byte range shorter than the shape is read as fewer values (or crashes in reshape).
def test_byte_length_that_does_not_match_the_shape_is_an_input_error(tmp_path: Path) -> None:
    header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}
    path_a, path_b = _pair(tmp_path, header, b"\x00\x00\x80\x3f", shape_b=2)
    with pytest.raises(cv.CompareInputError, match="byte length does not match its shape"):
        cv.compare_files(path_a, path_b)


# Bug: an entry whose byte range runs past the end of the file is read short.
def test_tensor_outside_the_file_is_an_input_error(tmp_path: Path) -> None:
    header = {"w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}
    path_a, path_b = _pair(tmp_path, header, b"\x00\x00\x80\x3f")
    with pytest.raises(cv.CompareInputError, match="'w' lies outside the file"):
        cv.compare_files(path_a, path_b)


# Bug: a header entry without its fields escapes as KeyError (exit 1) instead of an input error.
@pytest.mark.parametrize(
    "entry",
    [
        {"shape": [1], "data_offsets": [0, 4]},
        {"dtype": "F32", "shape": ["one"], "data_offsets": [0, 4]},
        {"dtype": "F32", "shape": [1], "data_offsets": 4},
    ],
    ids=["no-dtype", "shape-not-int", "offsets-not-a-pair"],
)
def test_malformed_header_entry_is_an_input_error(tmp_path: Path, entry: dict[str, Any]) -> None:
    path_a, path_b = _pair(tmp_path, {"w": entry}, b"\x00\x00\x80\x3f")
    with pytest.raises(cv.CompareInputError, match="malformed header entry 'w'"):
        cv.compare_files(path_a, path_b)


# Bug: the sha256 reads the whole file at once instead of streaming it in chunks.
def test_sha256_streams_in_bounded_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = bytes(range(256)) * 40_000  # 10,240,000 bytes
    path = tmp_path / "blob"
    path.write_bytes(payload)
    sizes: list[int] = []
    real_open = open

    class _Recording:
        def __init__(self, handle: Any) -> None:
            self.handle = handle

        def read(self, size: int = -1) -> bytes:
            sizes.append(size)
            return bytes(self.handle.read(size))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            self.handle.close()

    monkeypatch.setattr(cv, "_open_binary", lambda p: _Recording(real_open(p, "rb")))
    assert cv.sha256_file(path) == hashlib.sha256(payload).hexdigest()
    assert sizes
    assert all(0 < size <= 8 * 1024 * 1024 for size in sizes)


# Bug: the real hub exception type escapes as exit 1 (unexpected), or the script cannot run as a
# file. A fresh process against a cache holding only file a, at its pin and without refs, with
# HF_HUB_OFFLINE=1: a is found, b is the miss and its pinned download line is printed.
def test_script_against_a_half_filled_cache_exits_2_naming_the_missing_file(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "cache"
    _write(cache, _REPO_A, _PIN_A, _PATH_A, {"w": _f32([1.0])})
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_CACHE": str(cache),
        "HF_HOME": str(tmp_path / "empty-home"),
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--a",
            f"{_REPO_A}:{_PATH_A}",
            "--b",
            f"{_REPO_B}:{_PATH_B}",
            "--out",
            str(tmp_path / "r.json"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2, proc.stderr
    assert f"hf download {_REPO_B} {_PATH_B} --revision {_PIN_B}\n" in proc.stderr
    assert _REPO_A not in proc.stderr


@pytest.mark.parametrize(
    "spec", ["no-colon-here", ":vae/x.safetensors", "org/repo:", "org/repo:vae/x.safetensors@"]
)
def test_malformed_spec_is_a_usage_error(spec: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as info:
        cv.main(["--a", spec, "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(tmp_path / "r.json")])
    assert info.value.code == 2


# Bug: a damaged file (header length past the end) is an unexpected crash (1), not an input error.
def test_truncated_file_is_an_input_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_env: None
) -> None:
    good = _write(tmp_path, _REPO_B, _PIN_B, _PATH_B, {"w": _bf16([1.0])})
    bad = tmp_path / "models--x" / "snapshots" / _PIN_A / _PATH_A
    bad.parent.mkdir(parents=True)
    bad.write_bytes((10_000).to_bytes(8, "little") + b"{}")
    _serve(monkeypatch, {(_REPO_A, _PATH_A, _PIN_A): bad, (_REPO_B, _PATH_B, _PIN_B): good})
    code = cv.main(
        ["--a", f"{_REPO_A}:{_PATH_A}", "--b", f"{_REPO_B}:{_PATH_B}", "--out", str(tmp_path / "r")]
    )
    assert code == 2


def test_unexpected_failure_is_exit_1(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(cv, "compare_files", _boom)
    code, result = run({"w": _f32([1.0])}, {"w": _bf16([1.0])})
    assert code == 1
    assert result == {}
