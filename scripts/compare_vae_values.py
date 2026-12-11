"""Do two cached VAE safetensors files hold the same values once both are cast to bf16?

Purpose: FLUX.2 Klein 4B ships its VAE stored in BF16; the FLUX.2-dev / FLUX 3 VAE file (the same
bytes are published as `Comfy-Org/Lens` `vae/flux2-vae.safetensors`) stores F32. Their headers
already match (same 251 keys, same shapes). This script reads the values: if every tensor is
equal after a bf16 cast, the two files are one VAE at bf16, and TAEF2's measurements against the
Klein VAE describe the FLUX 3 VAE at bf16 too.

Usage:
    uv run python scripts/compare_vae_values.py
        --a black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors
        --b Comfy-Org/Lens:vae/flux2-vae.safetensors
        --out _artifacts/compare_vae_values/result.json

Each input is `<repo_id>:<path-in-repo>` or `<repo_id>:<path-in-repo>@<revision>`. Without an
explicit revision, a repo mflux pins (`ModelRevisions.PINNED`) is read at mflux's pinned commit,
the bytes mflux loads; a repo mflux does not pin is read at the cache's `main`. Both files must
already be in the local Hugging Face cache; the script never downloads
(`hf_hub_download(..., local_files_only=True)`). Download day, one at a time (about 0.5 GB), at
the commits mflux 0.24.0 pins:
    hf download black-forest-labs/FLUX.2-klein-4B vae/diffusion_pytorch_model.safetensors
        --revision e7b7dc27f91deacad38e78976d1f2b499d76a294
    hf download Comfy-Org/Lens vae/flux2-vae.safetensors
        --revision 393618fd7db3e370509f84390b9162b8fd839a25
A file missing from the cache exits 2 and prints the `hf download` line for it, with the
`--revision` that was asked for.

What is measured (all in the JSON at `--out`, written once the comparison finishes):
- Header: keys only in a, only in b, keys whose shapes differ, the dtype of every tensor and the
  dtype counts per file, and each file's `__metadata__`. Values are compared on the common,
  same-shape keys only.
- Per common tensor: both sides cast to bf16 (MLX, CPU stream), then an exact-equality flag, the
  number of unequal elements, and the max abs difference of the two bf16 values (as float32).
  Also the max abs difference before the cast (each side upcast to float32 from its stored
  dtype), as context. NaN at the same position counts as equal. Integer tensors (the I64
  `bn.num_batches_tracked`) are compared exactly in int64, without the cast.
- Summary: tensors compared, tensors equal, the unequal keys, and a verdict.
  `bn.running_mean` / `bn.running_var` are repeated under `bn`, on their own.
- Record: mlx, mflux, mlx-taef and huggingface_hub versions, hardware, UTC date, git commit, dirty
  flag and dirty files (via `scripts/ab_taef2_bn_domain.py`), plus for each input the repo id,
  the path in the repo, the cached snapshot revision read (`revision`), the revision asked for
  (`revision_requested`, None for the cache's main), whether that was mflux's pin
  (`revision_from_mflux_pin`), the size and the sha256 (streamed).

Memory: the header is parsed here and each tensor is read from its own byte range, so only one
tensor pair (plus its casts) is in memory at a time; nothing loads a whole file.

Measured on the real files (2026-12-11, M1 Max, MLX 0.32.2, mflux 0.24.0, clean tree): CPU
only, no model; hashing both files (about 0.5 GB) and comparing all 251 tensors took 1.5 s of
wall time (`wall_s`, from the parsed arguments to the finished comparison). Verdict
`equal_after_bf16_cast`, 251 of 251 tensors equal. The record is committed at
`_artifacts/compare_vae_values/result.json`.

Verdicts: `nothing_compared` when no tensor pair was compared (no shared key, every shared key
skipped for its shape or dtype, or no tensors at all), checked first; then `values_differ`,
`equal_after_bf16_cast` (clean header) and `equal_on_common_keys_only`.

Exit codes: 0 compared (equal or not; the verdict is in the JSON), 3 nothing compared (the JSON
is still written), 2 input or usage error, 1 unexpected failure.
"""

import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlx.core as mx  # noqa: E402  (after sys.path tweak)
import numpy as np  # noqa: E402

from scripts.ab_taef2_bn_domain import _environment, _package_version  # noqa: E402

_CHUNK_BYTES = 8 * 1024 * 1024
_MAX_HEADER_BYTES = 100 * 1024 * 1024
# Stored dtype -> (numpy little-endian dtype used to read the bytes, kind).
_DTYPES = {
    "F32": ("<f4", "float"),
    "F16": ("<f2", "float"),
    "BF16": ("<u2", "float"),  # read as raw 16-bit words, then viewed as bfloat16
    "I64": ("<i8", "int"),
    "I32": ("<i4", "int"),
    "I16": ("<i2", "int"),
    "I8": ("<i1", "int"),
    "U8": ("<u1", "int"),
}
_BN_SUFFIXES = ("bn.running_mean", "bn.running_var")
# run_showcase's hardware block also names its own generation and decode precision; a VAE file
# comparison has no such recipe.
_PRECISION_KEYS = frozenset({"quantize", "generation_dtype", "taef_decode_dtype"})


class CompareInputError(Exception):
    """A problem with the inputs (missing from the cache, damaged file): exit 2."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Resolved:
    """A cached file and the revisions behind it.

    `revision` is the snapshot its path names (None outside a snapshot), `revision_requested`
    the revision asked of the cache (None: its main), `revision_from_mflux_pin` whether that
    request was mflux's pin.
    """

    path: Path
    revision: str | None
    revision_requested: str | None
    revision_from_mflux_pin: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class _Entry:
    dtype: str
    shape: list[int]
    start: int
    end: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Header:
    entries: dict[str, _Entry]
    metadata: dict[str, str] | None
    data_start: int


def _open_binary(path: Path) -> BinaryIO:
    return path.open("rb")


def sha256_file(path: Path) -> str:
    """The file's sha256, read in 8 MiB chunks."""
    digest = hashlib.sha256()
    with _open_binary(path) as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(repo_id: str, path_in_repo: str, revision: str | None = None) -> Resolved:
    """The cached file for `repo_id:path_in_repo`; never downloads.

    Read at `revision` when given, else at mflux's pinned commit for a repo mflux pins (the
    bytes mflux loads), else at the cache's main. An mflux-filled cache holds the pinned
    snapshot and no refs/main, so the pin has to be asked for.
    """
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError
    from mflux.models.common.resolution.model_revisions import ModelRevisions

    from_pin = revision is None and ModelRevisions.get(repo_id) is not None
    requested = revision if revision is not None else ModelRevisions.get(repo_id)
    try:
        local = huggingface_hub.hf_hub_download(
            repo_id=repo_id, filename=path_in_repo, revision=requested, local_files_only=True
        )
    except LocalEntryNotFoundError as exc:
        command = f"hf download {repo_id} {path_in_repo}"
        if requested is not None:
            command += f" --revision {requested}"
        raise CompareInputError(
            f"{repo_id}:{path_in_repo} is not in the local Hugging Face cache; "
            f"download it first with: {command}"
        ) from exc
    path = Path(local)
    parts = path.parts
    snapshot = None
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            snapshot = parts[index + 1]
    return Resolved(
        path=path,
        revision=snapshot,
        revision_requested=requested,
        revision_from_mflux_pin=from_pin,
    )


def _read_header(path: Path) -> _Header:
    size = path.stat().st_size
    with _open_binary(path) as fh:
        prefix = fh.read(8)
        if len(prefix) < 8:
            raise CompareInputError(f"{path.name}: shorter than a safetensors header")
        length = int.from_bytes(prefix, "little")
        if length > min(size - 8, _MAX_HEADER_BYTES):
            raise CompareInputError(f"{path.name}: header length {length} exceeds the file")
        try:
            header = json.loads(fh.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CompareInputError(f"{path.name}: header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise CompareInputError(f"{path.name}: header is not a JSON object")
    metadata = header.pop("__metadata__", None)
    data_bytes = size - 8 - length
    entries: dict[str, _Entry] = {}
    for key, info in header.items():
        try:
            start, end = (int(v) for v in info["data_offsets"])
            entry = _Entry(
                dtype=str(info["dtype"]),
                shape=[int(d) for d in info["shape"]],
                start=start,
                end=end,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CompareInputError(f"{path.name}: malformed header entry {key!r}") from exc
        if not 0 <= entry.start <= entry.end <= data_bytes:
            raise CompareInputError(f"{path.name}: {key!r} lies outside the file")
        entries[key] = entry
    return _Header(entries=entries, metadata=metadata, data_start=8 + length)


def _read_tensor(fh: BinaryIO, header: _Header, key: str, name: str) -> mx.array:
    entry = header.entries[key]
    np_dtype = np.dtype(_DTYPES[entry.dtype][0])
    numel = int(np.prod(entry.shape, dtype=np.int64))
    if entry.end - entry.start != numel * np_dtype.itemsize:
        raise CompareInputError(f"{name}: {key!r} byte length does not match its shape")
    fh.seek(header.data_start + entry.start)
    raw = np.frombuffer(fh.read(entry.end - entry.start), dtype=np_dtype)
    array = mx.array(raw)
    if entry.dtype == "BF16":
        array = array.view(mx.bfloat16)
    return array.reshape(entry.shape)


def _compare_pair(a: mx.array, b: mx.array, kind: str) -> dict[str, Any]:
    numel = a.size
    if numel == 0:
        empty: dict[str, Any] = {"equal_bf16": True, "unequal_elements": 0, "numel": 0}
        return {**empty, "max_abs_diff_bf16": 0.0, "max_abs_diff_before_cast": 0.0}
    if kind == "float":
        a16 = a.astype(mx.bfloat16)
        b16 = b.astype(mx.bfloat16)
        same = (a16 == b16) | (mx.isnan(a16) & mx.isnan(b16))
        after = mx.where(same, 0.0, mx.abs(a16.astype(mx.float32) - b16.astype(mx.float32)))
        before_diff = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
        before_same = (a.astype(mx.float32) == b.astype(mx.float32)) | (mx.isnan(a) & mx.isnan(b))
        before = mx.where(before_same, 0.0, before_diff)
    else:
        same = a.astype(mx.int64) == b.astype(mx.int64)
        after = mx.abs(a.astype(mx.int64) - b.astype(mx.int64)).astype(mx.float32)
        before = after
    equal_count = mx.sum(same)
    max_after = mx.max(after).astype(mx.float32)
    max_before = mx.max(before).astype(mx.float32)
    mx.eval(equal_count, max_after, max_before)
    unequal = numel - int(np.asarray(equal_count))
    return {
        "equal_bf16": unequal == 0,
        "unequal_elements": unequal,
        "max_abs_diff_bf16": float(np.asarray(max_after)),
        "max_abs_diff_before_cast": float(np.asarray(max_before)),
        "numel": numel,
    }


def _file_facts(header: _Header) -> dict[str, Any]:
    return {
        "tensor_count": len(header.entries),
        "dtype_counts": dict(sorted(Counter(e.dtype for e in header.entries.values()).items())),
        "metadata": header.metadata,
    }


def compare_files(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Header and per-tensor value comparison of two safetensors files, one pair at a time."""
    ha, hb = _read_header(path_a), _read_header(path_b)
    keys_a, keys_b = set(ha.entries), set(hb.entries)
    common = sorted(keys_a & keys_b)
    shape_mismatch = {
        k: {"a": ha.entries[k].shape, "b": hb.entries[k].shape}
        for k in common
        if ha.entries[k].shape != hb.entries[k].shape
    }
    unsupported = {
        k: {"a": ha.entries[k].dtype, "b": hb.entries[k].dtype}
        for k in common
        if k not in shape_mismatch
        and (
            ha.entries[k].dtype not in _DTYPES
            or hb.entries[k].dtype not in _DTYPES
            or _DTYPES[ha.entries[k].dtype][1] != _DTYPES[hb.entries[k].dtype][1]
        )
    }
    tensors: dict[str, dict[str, Any]] = {}
    with _open_binary(path_a) as fa, _open_binary(path_b) as fb, mx.stream(mx.cpu):
        for key in common:
            if key in shape_mismatch or key in unsupported:
                continue
            a = _read_tensor(fa, ha, key, path_a.name)
            b = _read_tensor(fb, hb, key, path_b.name)
            result = _compare_pair(a, b, _DTYPES[ha.entries[key].dtype][1])
            del a, b
            tensors[key] = {
                "dtype_a": ha.entries[key].dtype,
                "dtype_b": hb.entries[key].dtype,
                "shape": ha.entries[key].shape,
                **result,
            }
    unequal_keys = [k for k, v in tensors.items() if not v["equal_bf16"]]
    only_a, only_b = sorted(keys_a - keys_b), sorted(keys_b - keys_a)
    header_clean = not (only_a or only_b or shape_mismatch or unsupported)
    if not tensors:
        verdict = "nothing_compared"
    elif unequal_keys:
        verdict = "values_differ"
    elif header_clean:
        verdict = "equal_after_bf16_cast"
    else:
        verdict = "equal_on_common_keys_only"
    bn_keys = sorted(k for k in keys_a | keys_b if k.endswith(_BN_SUFFIXES))
    return {
        "files": {"a": _file_facts(ha), "b": _file_facts(hb)},
        "header": {
            "only_in_a": only_a,
            "only_in_b": only_b,
            "shape_mismatch": shape_mismatch,
            "dtype_not_comparable": unsupported,
        },
        "tensors": tensors,
        "bn": {k: tensors.get(k) for k in bn_keys},
        "summary": {
            "tensors_compared": len(tensors),
            "tensors_equal": len(tensors) - len(unequal_keys),
            "unequal_keys": unequal_keys,
            "max_abs_diff_bf16": max(
                (v["max_abs_diff_bf16"] for v in tensors.values()), default=0.0
            ),
            "verdict": verdict,
        },
    }


def _spec(text: str) -> tuple[str, str, str | None]:
    usage = f"expected <repo_id>:<path-in-repo>[@<revision>], got {text!r}"
    repo_id, sep, rest = text.partition(":")
    path_in_repo, at, revision = rest.rpartition("@") if "@" in rest else (rest, "", "")
    if not (sep and repo_id and path_in_repo) or (at and not revision):
        raise argparse.ArgumentTypeError(usage)
    return repo_id, path_in_repo, (revision if at else None)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--a", type=_spec, required=True, metavar="REPO_ID:PATH[@REV]")
    parser.add_argument("--b", type=_spec, required=True, metavar="REPO_ID:PATH[@REV]")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def _record_environment() -> dict[str, Any]:
    env = _environment()
    env["hardware"] = {k: v for k, v in env["hardware"].items() if k not in _PRECISION_KEYS}
    env["huggingface_hub"] = _package_version("huggingface_hub")
    return env


def _write_json(out: Path, record: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    """Run the comparison; returns the exit code (argparse exits 2 itself on bad usage)."""
    args = _build_argparser().parse_args(argv)
    started = time.monotonic()
    try:
        inputs: dict[str, dict[str, Any]] = {}
        resolved: dict[str, Resolved] = {}
        for side, (repo_id, path_in_repo, revision) in (("a", args.a), ("b", args.b)):
            found = resolve(repo_id, path_in_repo, revision)
            resolved[side] = found
            inputs[side] = {
                "repo_id": repo_id,
                "path_in_repo": path_in_repo,
                "revision": found.revision,
                "revision_requested": found.revision_requested,
                "revision_from_mflux_pin": found.revision_from_mflux_pin,
                "size_bytes": found.path.stat().st_size,
                "sha256": sha256_file(found.path),
            }
        comparison = compare_files(resolved["a"].path, resolved["b"].path)
        files = comparison.pop("files")
        for side in ("a", "b"):
            inputs[side].update(files[side])
        record = {
            "environment": _record_environment(),
            "inputs": inputs,
            **comparison,
            "wall_s": round(time.monotonic() - started, 3),
        }
        _write_json(args.out, record)
    except CompareInputError as exc:
        print(f"compare_vae_values: {exc}", file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 1
    summary = record["summary"]
    print(
        f"{summary['verdict']}: {summary['tensors_equal']}/{summary['tensors_compared']} "
        f"tensors equal after the bf16 cast; record {args.out}"
    )
    return 3 if summary["verdict"] == "nothing_compared" else 0


if __name__ == "__main__":
    sys.exit(main())
