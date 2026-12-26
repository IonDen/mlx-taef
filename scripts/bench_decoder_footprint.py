"""Peak physical footprint of a whole process that decodes one FLUX.2 latent.

MLX's own peak counts what its allocator handed out. This script measures what macOS charges to
the process: MLX's buffers, the Python heap and every other page the process has written.
Clean pages of a file, such as a library's code, are not charged. It compares two decoders:

- `taef2`     TAEF2, loaded with `TAEF2.from_pretrained(include_encoder=False)`.
- `full-vae`  the decoder of mflux's full FLUX.2 VAE at bf16, built from the VAE file alone (no
              transformer, no text encoder). The VAE's own encoder is left out before any weight is
              read, and the image is the same without it.

Each unit is a fresh process that decodes the latent once, because the kernel keeps one peak per
process and never lowers it. The figure is `ri_lifetime_max_phys_footprint` from
`proc_pid_rusage`, read by the unit itself right after the uint8 image is evaluated and before the
image is hashed or saved. The same reading, taken after the imports and before the decoder is
built, is the unit's baseline. It is a peak too, so it cannot be subtracted: it only shows whether
the start-up or the decode set the figure.

Only the decoder differs between the two. Both import the same modules before the baseline
reading, mflux and its FLUX.2 VAE code included, so the TAEF2 figure is not lower because its
process imported less. A program that uses TAEF2 without mflux imports less than this. Both run
under the same wired cap, MLX cache limit and memory watchdog. Neither imports torch; a unit that
finds it loaded fails. Each record has the sha256 of the latent, taken before it is loaded, and of
the weight file its decoder used, taken after the footprint reading.

The order swaps every rep: taef2 runs first in odd reps, full-vae in even ones, so an even number
of reps puts each first equally often. The default is six reps, twelve units. Each unit writes its
record, `<arm>.rep<N>.json`, when it finishes, with its image beside it. A second run measures a
unit again only when its record is not `ok`, belongs to another arm or rep, or was made with
another commit, source state, package version, machine, latent or setting, and says which. The
earlier record stays in the folder with its image: both are renamed with the UTC time,
`<arm>.rep<N>.<time>.json`, and neither a later run nor `--summarize` reads them. Records above
`--reps`, left by a longer run, are renamed the same way before the summary. The run stops at the
first unit that fails, or whose record names another input than it was given, with exit code 1.

The summary needs reps 1 to N of both decoders, all measured with the same code, versions,
machine, latent and limits, and every rep of a decoder with the same weights. Otherwise it prints
what differs or is missing, and no table.

Every unit runs in this script's own process group, so a memory supervisor that watches the
script's group counts the units and can stop them too.

Nothing is downloaded. The VAE file and the converted TAEF2 decoder must already be in the local
caches; `--dry-run` checks both, prints the units and the settings, and builds no model.

Usage:
    uv run python scripts/bench_decoder_footprint.py --out-dir RUN_DIR --dry-run
    uv run python scripts/bench_decoder_footprint.py --out-dir RUN_DIR
    uv run python scripts/bench_decoder_footprint.py --summarize RUN_DIR
"""

import argparse
import ctypes
import importlib
import inspect
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mlx_taef.errors import TaefError  # noqa: E402  (after sys.path tweak)
from scripts import ab_taef2_bn_domain as ab  # noqa: E402
from scripts import bench_decode, run_showcase  # noqa: E402

ARMS = ("taef2", "full-vae")
_DEFAULT_LATENT = run_showcase._FIXTURE_DIR / "flux2_klein_base_4b.safetensors"
_GIB = 1024**3
_MIB = 1024**2
# Both arms run under the full VAE's wired cap and cache limit: the larger decode sets them.
_LIMITS_OF = "vanilla_vae"
# The watchdog's budget ends first, so a unit that hangs records why before its parent kills it.
_WALL_BUDGET_S = 270.0
_PARENT_TIMEOUT_S = 300.0
_RECORD_NAME = re.compile(rf"({'|'.join(ARMS)})\.rep([1-9][0-9]*)\.json")

# Everything either decoder's build imports, loaded by both arms before the baseline reading.
_SHARED_MODULES = (
    "mlx_taef.api",
    "mlx_taef.download",
    "mlx_taef.integrations.mflux",
    "scripts.compare_vae_values",
    "mflux.models.common.resolution.model_revisions",
    "mflux.models.common.vae.block_decoder",
    "mflux.models.common.weights.loading.weight_applier",
    "mflux.models.common.weights.loading.weight_loader",
    "mflux.models.flux2.model.flux2_vae.vae",
    "mflux.models.flux2.weights.flux2_weight_definition",
)


# The footprint reader

_RUSAGE_INFO_V4 = 4


class _RusageInfoV4(ctypes.Structure):
    """`struct rusage_info_v4` from macOS's sys/resource.h; only the field used here is named."""

    _fields_ = (
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("before", ctypes.c_uint64 * 28),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("after", ctypes.c_uint64 * 6),
    )


def _lifetime_peak_footprint(*, libc: Any = None) -> int:
    """This process's lifetime peak physical footprint in bytes; raises when macOS has none."""
    call = getattr(libc or ctypes.CDLL(None), "proc_pid_rusage", None)
    if call is None:
        raise TaefError("this system has no proc_pid_rusage; the footprint needs macOS")
    info = _RusageInfoV4()
    code = call(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(info))
    if code != 0:
        raise TaefError(f"proc_pid_rusage failed with {code}; no footprint for this process")
    if info.ri_lifetime_max_phys_footprint == 0:
        raise TaefError("macOS reported a lifetime peak footprint of 0 bytes")
    return int(info.ri_lifetime_max_phys_footprint)


# Records


def _settings() -> dict[str, Any]:
    """What a unit is run with, the same for both arms; a record made with others is stale."""
    return {
        "wired_cap_gb": bench_decode._resolve_cap_gb(condition=_LIMITS_OF),
        "cache_limit_bytes": ab._cache_limit_bytes(_LIMITS_OF),
        "wall_budget_s": _WALL_BUDGET_S,
        "full_vae_quantize": "bf16",
    }


def _unit_path(out_dir: Path, arm: str, rep: int, suffix: str = ".json") -> Path:
    return out_dir / f"{arm}.rep{rep}{suffix}"


def _write_record(path: Path, record: dict[str, Any]) -> None:
    """Write beside `path`, then rename: a reader sees the whole record or none."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(record, indent=2))
    partial.replace(path)


def _set_aside(out_dir: Path, arm: str, rep: int) -> None:
    """Rename what an earlier run of this unit left, under one name that no reader looks for."""
    suffixes = (".json", ".abort.json", ".png")
    stamp = label = ab._utc_now().strftime("%Y%m%dT%H%M%SZ")
    count = 1
    # A rename replaces its target without a word, so find a label none of the three has used.
    while any(_unit_path(out_dir, arm, rep, f".{label}{suffix}").exists() for suffix in suffixes):
        count += 1
        label = f"{stamp}-{count}"
    for suffix in suffixes:
        old = _unit_path(out_dir, arm, rep, suffix)
        if old.exists():
            old.rename(_unit_path(out_dir, arm, rep, f".{label}{suffix}"))


def _identity(record: dict[str, Any]) -> dict[str, Any]:
    """What two records must share to be compared: code, versions, machine, latent, settings."""
    environment = record.get("environment") or {}
    hardware = environment.get("hardware") or {}
    return {
        **{key: environment.get(key) for key in ("git_commit", "mlx", "mflux", "mlx-taef")},
        "source": ab._source_state(environment),
        **{key: hardware.get(key) for key in ("chip", "ram_gb", "os", "python_version")},
        "latent_sha256": record.get("latent_sha256"),
        "settings": record.get("settings"),
    }


def _differences(old: dict[str, Any], new: dict[str, Any]) -> str:
    return ", ".join(
        f"{key} {old.get(key)} -> {new.get(key)}"
        for key in {**old, **new}
        if old.get(key) != new.get(key)
    )


def _misnamed(path: Path, record: dict[str, Any]) -> str | None:
    """Whose record this is when it is not the one its file name says; None when it is."""
    arm, rep = record.get("arm"), record.get("rep")
    return None if path.name == f"{arm}.rep{rep}.json" else f"the record is of {arm} rep {rep}"


def _rerun_reason(path: Path, current: dict[str, Any]) -> str | None:
    """Why this unit must run, or run again; None when its record can stand."""
    try:
        record = json.loads(path.read_text())
    except FileNotFoundError:
        return "no record"
    except (OSError, ValueError):
        return "unreadable record"
    if record.get("status") != "ok":
        return f"last status {record.get('status')}"
    misnamed = _misnamed(path, record)
    if misnamed:
        return misnamed
    changed = _differences(_identity(record), _identity(current))
    return f"measured with {changed}" if changed else None


# One unit


def _import_shared_modules() -> None:
    for name in _SHARED_MODULES:
        importlib.import_module(name)


def _weight_files(arm: str) -> list[Path]:
    """The files in the local caches that hold an arm's weights."""
    if arm == "full-vae":
        snapshot = bench_decode._pinned_vae_snapshot(bench_decode._FLUX2_VAE_REPO)
        return bench_decode._vae_safetensors(snapshot)
    from mlx_taef import download
    from mlx_taef.kernels import KERNELS

    key = KERNELS["taef2"].source.cache_key(role="decoder")
    return [download.CACHE_ROOT / "converted" / f"{key}.mlx.safetensors"]


def _weight_bytes(model: Any) -> int:
    from mlx.utils import tree_flatten

    return sum(array.nbytes for _, array in tree_flatten(model.parameters()))


def _build(arm: str, latent: Any, height: int, width: int) -> tuple[Any, dict[str, Any]]:
    """Build one arm's decoder; return the decode call and the facts about its weights."""
    if arm == "full-vae":
        full_vae = bench_decode._prep_full_vae_flux2(
            latent, height, width, quantize=None, include_encoder=False, hash_files=False
        )
        # Both preps return only a call; the model it decodes with is the one it closes over.
        vae = inspect.getclosurevars(full_vae._decode).nonlocals["vae"]
        return full_vae, {
            **full_vae.reference_info,
            "encoder_left_out": "encoder" not in vae and "quant_conv" not in vae,
            "weight_bytes": _weight_bytes(vae),
        }
    from mlx_taef.kernels import KERNELS

    decode = bench_decode._prep_taef2(latent, height, width)
    decoder = inspect.getclosurevars(decode).nonlocals["taef"].decoder
    source = KERNELS["taef2"].source
    facts = {
        "family": "taef2",
        "repo_id": source.repo,
        "revision": source.revision,
        "weight_dtypes": bench_decode._weight_dtypes(decoder),
        "weight_bytes": _weight_bytes(decoder),
    }
    return decode, facts


def _measure(args: argparse.Namespace) -> dict[str, Any]:
    """Decode the latent once in this process and return the unit's `ok` record."""
    import mlx.core as mx

    installed_cap_gb = ab._install_worker_limits(_LIMITS_OF)
    watchdog = run_showcase._install_live_watchdog(
        _unit_path(args.out_dir, args.worker, args.rep, ".abort.json"),
        f"{args.worker}_rep{args.rep}",
        wall_budget_s=_WALL_BUDGET_S,
        cache_limit_bytes=ab._cache_limit_bytes(_LIMITS_OF),
    )
    try:
        _import_shared_modules()
        environment = ab._environment()
        modules = set(sys.modules)
        baseline = _lifetime_peak_footprint()
        started = time.perf_counter()
        arrays: Any = mx.load(str(args.latent))
        height, width = int(arrays["height"].item()), int(arrays["width"].item())
        decode, decoder = _build(args.worker, arrays["latent"], height, width)
        image = decode()
        mx.eval(image)
        footprint = _lifetime_peak_footprint()
        wall_s = time.perf_counter() - started
        mlx_peak = mx.get_peak_memory()
        late_imports = sorted(set(sys.modules) - modules)
    finally:
        watchdog.stop()
    if "torch" in sys.modules:
        raise TaefError("torch is loaded in this process; its memory would count as the decoder's")

    from scripts.compare_vae_values import sha256_file

    decoder["weight_files_sha256"] = {
        file.name: sha256_file(file) for file in _weight_files(args.worker)
    }
    image_path = _unit_path(args.out_dir, args.worker, args.rep, ".png")
    ab._save_png(image, image_path)
    return {
        "status": "ok",
        "footprint_bytes": footprint,
        "baseline_footprint_bytes": baseline,
        "mlx_peak_bytes": mlx_peak,
        # From the end of the imports to the evaluated image: load, build and decode.
        "wall_s": round(wall_s, 3),
        "decoder": decoder,
        "height": height,
        "width": width,
        "image": image_path.name,
        "image_sha256": ab._sha256(image_path),
        "imported_after_baseline": late_imports,
        "installed_cap_gb": installed_cap_gb,
        "watchdog": watchdog.policy,
        "watchdog_observed": watchdog.observed,
        "environment": environment,
    }


def _unit_facts(args: argparse.Namespace, arm: str, rep: int) -> dict[str, Any]:
    return {
        "arm": arm,
        "rep": rep,
        "reps": args.reps,
        "latent": args.latent.name,
        "latent_sha256": ab._sha256(args.latent),
        "settings": _settings(),
    }


def _worker_main(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Before the measurement: the record names the latent as it was when the unit loaded it.
    facts = _unit_facts(args, args.worker, args.rep)
    try:
        outcome = _measure(args)
    except Exception as exc:  # the reason belongs in the record, whatever stopped the unit
        outcome = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "environment": ab._environment(),
        }
    _write_record(_unit_path(args.out_dir, args.worker, args.rep), {**facts, **outcome})
    return 0 if outcome["status"] == "ok" else 1


# The run


def _run_unit(command: list[str], timeout_s: float) -> int | None:
    """Run one unit; its exit code, or None when it ran out of time.

    The unit stays in this script's process group: a supervisor that watches the group then counts
    and stops the unit too. However this ends (timeout, Ctrl-C, SIGTERM), a unit still running is
    killed.
    """
    process: subprocess.Popen[bytes] | None = None
    terminated = False

    def _on_sigterm(signum: int, frame: Any) -> None:
        nonlocal terminated
        terminated = True
        # An exit from inside `Popen` would leave a started unit that nobody can name, so a signal
        # that lands there is only noted, and acted on as soon as the unit is known.
        if process is not None:
            process.kill()
            sys.exit(128 + signum)

    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    try:
        process = subprocess.Popen(command, env=environment)
        if terminated:
            sys.exit(128 + signal.SIGTERM)
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return None
    finally:
        if process is not None:
            process.kill()  # does nothing to a unit that has already ended
            process.wait()
        signal.signal(signal.SIGTERM, previous)


def _failure(
    out_dir: Path, arm: str, rep: int, code: int | None, problem: str | None
) -> dict[str, Any]:
    """Say why a unit does not count: its watchdog, its own error, the timeout, the code.

    `problem` is what is wrong with its record, the reason given when the unit itself ended well.
    """
    try:
        abort = json.loads(_unit_path(out_dir, arm, rep, ".abort.json").read_text())
        return {"status": "aborted", "error": run_showcase._describe_watchdog_abort(abort)}
    except (OSError, ValueError):
        pass
    try:
        record = json.loads(_unit_path(out_dir, arm, rep).read_text())
        if record["status"] == "failed":
            return {"status": "failed", "error": record["error"]}
    except (OSError, ValueError, KeyError):
        pass
    if code is None:
        return {"status": "failed", "error": f"killed after {_PARENT_TIMEOUT_S:.0f} s"}
    if code == 0:
        return {"status": "failed", "error": f"the unit's record does not count: {problem}"}
    return {"status": "failed", "error": f"the unit ended with exit code {code}"}


def _check_inputs(latent: Path, environment: dict[str, Any]) -> list[str]:
    """Print what the run needs, found or not; return the problems. Builds and loads no model."""
    problems = []
    try:
        integrity = run_showcase._check_latent_sha(latent)
        family = ab._latent_metadata(latent).get("family", ab._FLUX2_FAMILY)
        print(f"latent: {latent} (sha256 {ab._sha256(latent)}, sidecar {integrity['status']})")
        if integrity["status"] == "mismatch":
            problems.append(f"{latent.name} does not match its .sha256 file")
        if family != ab._FLUX2_FAMILY:
            problems.append(f"{latent.name} is a {family} latent; both decoders need FLUX.2 Klein")
    except TaefError as exc:
        problems.append(str(exc))
    try:
        snapshot = bench_decode._pinned_vae_snapshot(bench_decode._FLUX2_VAE_REPO)
        print(f"full VAE: in the local cache ({snapshot})")
    except TaefError as exc:
        problems.append(str(exc))
    (converted,) = _weight_files("taef2")
    if converted.is_file():
        print(f"TAEF2 decoder: in the local cache ({converted})")
    else:
        problems.append(
            f"the converted TAEF2 decoder is not in the local cache ({converted}), and converting "
            "it would count toward a unit's peak; fetch it first:\n"
            "  mlx-taef bench --variant taef2"
        )
    if ab._source_state(environment) is None:
        problems.append("git cannot tell which source this is, so no record could be compared")
    return problems


def _run(args: argparse.Namespace) -> int:
    environment = ab._environment()
    print(f"settings: {json.dumps(_settings())}")
    print(f"parent timeout: {_PARENT_TIMEOUT_S:.0f} s per unit")
    problems = _check_inputs(args.latent, environment)
    for problem in problems:
        print(f"[problem] {problem}")
    if problems and not args.dry_run:
        return 1

    for rep in range(1, args.reps + 1):
        for arm in ARMS if rep % 2 else ARMS[::-1]:
            path = _unit_path(args.out_dir, arm, rep)
            if not args.latent.is_file():
                reason: str | None = "no latent"
            else:
                current = {**_unit_facts(args, arm, rep), "environment": environment}
                reason = _rerun_reason(path, current)
            if reason is None:
                print(f"[skip] {arm} rep {rep}: already measured", flush=True)
                continue
            print(
                f"[{'would run' if args.dry_run else 'run'}] {arm} rep {rep}: {reason}", flush=True
            )
            if args.dry_run:
                continue
            args.out_dir.mkdir(parents=True, exist_ok=True)
            _set_aside(args.out_dir, arm, rep)
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", arm]
            command += ["--rep", str(rep), "--reps", str(args.reps)]
            command += ["--latent", str(args.latent), "--out-dir", str(args.out_dir)]
            code = _run_unit(command, _PARENT_TIMEOUT_S)
            problem = _rerun_reason(path, current)
            if code != 0 or problem:
                failure = _failure(args.out_dir, arm, rep, code, problem)
                _write_record(path, {**current, "environment": ab._environment(), **failure})
                print(f"[stop] {arm} rep {rep} {failure['status']}: {failure['error']}")
                return 1
    if args.dry_run:
        return 1 if problems else 0
    for arm, rep, _ in _records_in(args.out_dir):
        if rep > args.reps:
            print(f"[aside] {arm} rep {rep}: above --reps {args.reps}")
            _set_aside(args.out_dir, arm, rep)
    return _summarize(args.out_dir)


# The summary


def _records_in(out_dir: Path) -> list[tuple[str, int, Path]]:
    """The folder's record files with the arm and rep each name says, in that order."""
    named = [(_RECORD_NAME.fullmatch(path.name), path) for path in out_dir.glob("*.json")]
    return sorted((match[1], int(match[2]), path) for match, path in named if match)


# What a record must say before it can be compared or shown.
_NEEDED = (
    "footprint_bytes",
    "baseline_footprint_bytes",
    "mlx_peak_bytes",
    "height",
    "width",
    "watchdog",
    "decoder",
)


def _load_records(out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """The folder's records by arm, in rep order; raises when they cannot stand in one table."""
    units = _records_in(out_dir)
    records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    first: tuple[str, dict[str, Any]] | None = None
    decoders: dict[str, tuple[str, dict[str, Any]]] = {}
    for arm, _, path in units:
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise TaefError(f"{path.name} cannot be read: {exc}") from exc
        if record.get("status") != "ok":
            raise TaefError(f"{path.name} is {record.get('status')}: {record.get('error')}")
        misnamed = _misnamed(path, record)
        if misnamed:
            raise TaefError(f"{path.name}: {misnamed}")
        for key in _NEEDED:
            if not record.get(key):
                raise TaefError(f"{path.name} has no {key}")
        decoder = record["decoder"]
        if not decoder.get("weight_files_sha256"):
            raise TaefError(f"{path.name} has no weight_files_sha256 for its decoder")
        alike = {
            **_identity(record),
            "installed_cap_gb": record.get("installed_cap_gb"),
            "watchdog": record["watchdog"],
        }
        if alike["source"] is None:
            raise TaefError(f"{path.name} does not say which source it was measured with")
        # Everything above is shared by all records, the decoder by those of one arm.
        first = first or (path.name, alike)
        first_of_arm = decoders.setdefault(arm, (path.name, decoder))
        for (name, facts), own in ((first, alike), (first_of_arm, decoder)):
            changed = _differences(facts, own)
            if changed:
                raise TaefError(f"{name} and {path.name} were not measured alike: {changed}")
        records[arm].append(record)
    have = {(arm, rep) for arm, rep, _ in units}
    last = max((rep for _, rep in have), default=1)
    wanted = [(arm, rep) for rep in range(1, last + 1) for arm in ARMS]
    missing = ", ".join(
        f"no record for {arm} rep {rep}" for arm, rep in wanted if (arm, rep) not in have
    )
    if missing:
        raise TaefError(f"{missing} in {out_dir}")
    return records


def _summarize(out_dir: Path) -> int:
    """Print the table; 1 with the reason on stderr when the records do not belong together."""
    try:
        records = _load_records(out_dir)
    except TaefError as exc:
        print(f"no summary: {exc}", file=sys.stderr)
        return 1

    def _gib(arm: str, key: str) -> list[float]:
        return [record[key] / _GIB for record in records[arm]]

    sample = records[ARMS[0]][0]
    identity = _identity(sample)
    watchdog = sample["watchdog"]
    print(f"latent {sample['latent']}, sha256 {identity.pop('latent_sha256')}")
    print(f"image {sample['width']}x{sample['height']}")
    print(", ".join(f"{key} {value}" for key, value in identity.items() if key != "settings"))
    print(
        f"limits: wired cap {sample.get('installed_cap_gb')} GiB, MLX cache limit "
        f"{watchdog['cache_limit_bytes'] / _GIB:g} GiB, watchdog stops at "
        f"{watchdog['ceiling_bytes'] / _GIB:g} GiB or {watchdog['wall_budget_s']:g} s"
    )
    for arm in ARMS:
        decoder = records[arm][0]["decoder"]
        weights = f"{', '.join(decoder['weight_dtypes'])}, {decoder['weight_bytes'] / _MIB:.1f} MiB"
        mode = f", decode mode {decoder['decode_mode']}" if "decode_mode" in decoder else ""
        encoder = ", encoder left out" if decoder.get("encoder_left_out") else ""
        print(f"{arm} weights: {weights}{mode}{encoder}")
    print()
    print("Lifetime peak physical footprint of the process, up to its first decoded image, GiB:")
    print(f"{'arm':<10}{'n':>3}{'median':>9}{'min':>9}{'max':>9}{'baseline (median)':>20}")
    for arm in ARMS:
        peaks = _gib(arm, "footprint_bytes")
        baseline = statistics.median(_gib(arm, "baseline_footprint_bytes"))
        print(
            f"{arm:<10}{len(peaks):>3}{statistics.median(peaks):>9.3f}"
            f"{min(peaks):>9.3f}{max(peaks):>9.3f}{baseline:>20.3f}"
        )
    small, large = (statistics.median(_gib(arm, "footprint_bytes")) for arm in ARMS)
    print(f"medians, full-vae against taef2: difference {large - small:.3f} GiB, ", end="")
    print(f"ratio {large / small:.2f}")
    print("Both come from the two medians; no baseline is subtracted.")
    for arm in ARMS:
        for record in records[arm]:
            if record["footprint_bytes"] == record["baseline_footprint_bytes"]:
                print(
                    f"{arm} rep {record['rep']}: the peak equals the baseline, so the start-up set "
                    "it and not the decode"
                )
        late = {name for record in records[arm] for name in record["imported_after_baseline"]}
        if late:
            print(f"{arm}: imported after the baseline: {', '.join(sorted(late))}")
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out-dir", type=Path, help="Folder for the records and images.")
    parser.add_argument("--reps", type=int, default=6, help="Units per decoder (default 6).")
    parser.add_argument(
        "--latent",
        type=Path,
        default=_DEFAULT_LATENT,
        help="A packed FLUX.2 Klein latent (default: the repository's test latent).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the units and checks; build no model."
    )
    parser.add_argument(
        "--summarize", type=Path, metavar="DIR", help="Print the table from DIR's records alone."
    )
    parser.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--rep", type=int, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the units, one worker, or the summary."""
    parser = _build_argparser()
    args = parser.parse_args(argv)
    if args.summarize is not None:
        return _summarize(args.summarize)
    if args.out_dir is None:
        parser.error("--out-dir is required")
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    if args.worker is None:
        return _run(args)
    if args.rep is None:
        parser.error("--worker needs --rep")
    return _worker_main(args)


if __name__ == "__main__":
    sys.exit(main())
