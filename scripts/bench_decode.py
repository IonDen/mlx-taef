"""Subprocess-per-rep decoder bench worker + orchestrator.

Reused by `scripts/run_showcase.py` for the `taef*_vs_vae` scenarios.
Standalone CLI for regression-tracking.

Sentinel contract (deliberate tightening of mlx-teacache template):
- `::BENCH_RESULT::<json>` is line-start, exactly one per worker,
  JSON one-liner.
- Multiple sentinels in one worker's stdout raise TaefError.
- Missing sentinel raises TaefError.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Allow running as `python scripts/bench_decode.py` (worker subprocesses spawn
# us this way). Adds the repo root to sys.path so `scripts._caps` resolves.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mlx_taef._memory_caps import get_memory_cap_hint  # noqa: E402  (after sys.path tweak)
from mlx_taef.errors import TaefError  # noqa: E402
from scripts._caps import FULL_VAE_CAP_GB  # noqa: E402


def _repo_relative(path: Path) -> str:
    """Render an artifact path repo-relative for reports; foreign paths keep only the name.

    Committed reports must not carry absolute paths (they leak the local home directory).
    """
    try:
        return str(path.resolve().relative_to(_REPO_ROOT))
    except ValueError:
        return path.name


SENTINEL_PREFIX = "::BENCH_RESULT::"

# Per-condition subprocess timeouts (seconds). Full-VAE workers cold-load
# a multi-GB flux pipeline before they decode, plus possibly download
# from HF on first run; 1200s leaves margin for those. Taef workers load
# a ~4 MB decoder so 600s is generous.
_SUBPROCESS_TIMEOUT_S = {
    "taef1": 600,
    "taef2": 600,
    "zimage": 600,
    "vanilla_vae": 1200,
}


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent", type=Path, required=True, help="Input safetensors latent.")
    parser.add_argument(
        "--condition",
        required=True,
        choices=["taef1", "taef2", "zimage", "vanilla_vae"],
        help="Which decoder to run.",
    )
    parser.add_argument(
        "--flux-variant",
        default="flux2-klein-base-4b",
        choices=list(FULL_VAE_CAP_GB.keys()),
        help="Which full Flux variant the vanilla_vae condition uses.",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Reps for the orchestrator (default 5 for taef, 3 for full VAE).",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("_artifacts/showcase"))

    # Worker-mode flags (hidden from typical user; orchestrator passes these to itself).
    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rep", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--save-to", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--applied-cap-gb", type=int, help=argparse.SUPPRESS)

    return parser


def _resolve_cap_gb(*, condition: str, flux_variant: str = "flux2-klein-base-4b") -> int | None:
    """Per-condition cap policy. See spec Section 3 'Per-condition cap policy'."""
    if condition in ("taef1", "taef2", "zimage"):
        return get_memory_cap_hint(condition)
    if condition == "vanilla_vae":
        return FULL_VAE_CAP_GB[flux_variant]
    raise TaefError(f"unknown condition: {condition!r}")


def _emit_sentinel(result: dict[str, Any]) -> str:
    """Format the sentinel as a single line. Caller prints it."""
    return SENTINEL_PREFIX + json.dumps(result)


def _parse_worker_stdout(stdout: str) -> dict[str, Any]:
    """Extract the single sentinel from worker stdout.

    Contract: line-start, exactly one per worker, JSON one-liner.
    """
    sentinel_lines = [line for line in stdout.splitlines() if line.startswith(SENTINEL_PREFIX)]
    if len(sentinel_lines) == 0:
        raise TaefError(f"no sentinel found in worker stdout (stdout: {stdout[:500]!r})")
    if len(sentinel_lines) > 1:
        raise TaefError(
            f"multiple sentinels in worker stdout (got {len(sentinel_lines)}, expected 1)"
        )
    payload_str = sentinel_lines[0][len(SENTINEL_PREFIX) :]
    try:
        payload: dict[str, Any] = json.loads(payload_str)
    except json.JSONDecodeError as e:
        # Re-raise as TaefError so the orchestrator's TaefError funnel
        # catches it and marks the rep failed instead of aborting the
        # entire showcase run.
        raise TaefError(
            f"malformed sentinel JSON (probable partial flush): {e}; "
            f"payload was {payload_str[:200]!r}"
        ) from e
    return payload


# The decode-rep worker's cache bound. After the untimed warmup the pool holds that decode's
# freed transients, and the timed decode reuses them; the pool cannot exceed the rep's peak
# active (the heaviest, the FLUX.1 VAE at 512x512, reaches 3.7 GiB including its resident
# weights), so a bound at 4 GiB keeps the warm pool intact and the committed steady-state
# timings comparable. Every rep sits far below the 28 GiB memory arm either way.
_BENCH_CACHE_LIMIT_BYTES = 4 * 1024**3


def _watchdog_abort_path(save_to: Path) -> Path:
    """Where this rep's watchdog abort artifact would be written, if any.

    Sits next to the rep's webp output rather than overloading the sentinel/JSON-report
    plumbing, so a worker that dies via os._exit() (skipping the print of a sentinel
    line) still leaves an honest, discoverable record.
    """
    return save_to.with_name(save_to.stem + ".watchdog_abort.json")


def _worker_wall_budget_s(condition: str, *, margin_s: float = 30.0) -> float:
    """Watchdog wall budget for `condition`'s worker.

    Strictly under the orchestrator's subprocess.run(timeout=...) for that condition, so
    a wall-budget breach is reachable (the watchdog's own thread can report
    `reason="wall_budget"` with an honest artifact) instead of the subprocess timeout
    always firing first with no artifact at all.
    """
    return _SUBPROCESS_TIMEOUT_S.get(condition, 600) - margin_s


def _run_one_rep(
    *,
    latent_path: Path,
    condition: str,
    flux_variant: str,
    rep: int,
    save_to: Path,
    cap_gb: int | None,
) -> dict[str, Any]:
    """Spawn the worker subprocess for one rep; return its parsed sentinel."""
    cmd = [
        sys.executable,
        __file__,
        "--worker-mode",
        "--latent",
        str(latent_path),
        "--condition",
        condition,
        "--flux-variant",
        flux_variant,
        "--rep",
        str(rep),
        "--save-to",
        str(save_to),
    ]
    if cap_gb is not None:
        cmd.extend(["--applied-cap-gb", str(cap_gb)])

    timeout_s = _SUBPROCESS_TIMEOUT_S.get(condition, 600)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {
            "condition": condition,
            "rep": rep,
            "status": "failed",
            "error": f"timeout after {timeout_s}s",
        }

    if proc.returncode != 0:
        abort_path = _watchdog_abort_path(save_to)
        if abort_path.exists():
            try:
                abort_payload = json.loads(abort_path.read_text())
            except (OSError, json.JSONDecodeError):
                abort_payload = None
            if isinstance(abort_payload, dict) and abort_payload.get("status") == "aborted":
                from scripts.run_showcase import _describe_watchdog_abort

                return {
                    "condition": condition,
                    "rep": rep,
                    "status": "failed",
                    "error": f"watchdog aborted: {_describe_watchdog_abort(abort_payload)}",
                }
        # Cap rejected at startup, OOM, jetsam, etc. Parse stderr for hints.
        return {
            "condition": condition,
            "rep": rep,
            "status": "failed",
            "error": f"exit {proc.returncode}: {proc.stderr[:300]}",
        }
    try:
        return _parse_worker_stdout(proc.stdout)
    except TaefError as e:
        return {
            "condition": condition,
            "rep": rep,
            "status": "failed",
            "error": str(e),
        }


def _run_orchestrator(
    *,
    latent_path: Path,
    condition: str,
    reps: int,
    save_dir: Path,
    flux_variant: str = "flux2-klein-base-4b",
    cap_gb_override: int | None = None,
) -> dict[str, Any]:
    """Run all reps for one condition; aggregate.

    `cap_gb_override` (when set) replaces the per-condition default cap
    from `_resolve_cap_gb`. Used by `run_showcase.py --cap-gb` to let
    operators try a different cap during reproduction.
    """
    if cap_gb_override is not None:
        cap_gb: int | None = cap_gb_override
    else:
        cap_gb = _resolve_cap_gb(condition=condition, flux_variant=flux_variant)
    save_dir.mkdir(parents=True, exist_ok=True)

    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for rep in range(reps):
        save_to = save_dir / f"{condition}_rep{rep}.webp"
        result = _run_one_rep(
            latent_path=latent_path,
            condition=condition,
            flux_variant=flux_variant,
            rep=rep,
            save_to=save_to,
            cap_gb=cap_gb,
        )
        if result.get("status") == "failed":
            failures.append(result)
        else:
            successes.append(result)

    if failures:
        failure_summary = (
            "all reps failed" if len(failures) == reps else f"{len(failures)} of {reps} reps failed"
        )
        raise TaefError(f"{failure_summary} for condition={condition}: {failures}")

    per_rep_seconds = [r["elapsed_s"] for r in successes]
    per_rep_peak = [r.get("peak_memory_gb", 0.0) for r in successes]
    installed_caps = sorted(
        {r.get("installed_cap_gb") for r in successes if r.get("installed_cap_gb") is not None}
    )
    # The watchdog policy is identical across reps of one condition (same worker code path);
    # the observed active+cache peak is per rep, like peak_memory_gb.
    watchdog_policies = [r["watchdog"] for r in successes if r.get("watchdog") is not None]
    per_rep_peak_total = [
        r["watchdog_observed"]["peak_total_memory_bytes"] / 1024**3
        for r in successes
        if r.get("watchdog_observed") is not None
    ]
    return {
        "condition": condition,
        "applied_cap_gb": cap_gb,
        "installed_cap_gb": installed_caps[0] if len(installed_caps) == 1 else installed_caps,
        "watchdog": watchdog_policies[0] if watchdog_policies else None,
        "per_rep_peak_total_memory_gb": per_rep_peak_total,
        "max_peak_total_memory_gb": max(per_rep_peak_total) if per_rep_peak_total else None,
        "reps": len(successes),
        "per_rep_seconds": per_rep_seconds,
        "median_seconds": statistics.median(per_rep_seconds),
        "min_seconds": min(per_rep_seconds),
        "max_seconds": max(per_rep_seconds),
        "per_rep_peak_memory_gb": per_rep_peak,
        "median_peak_memory_gb": statistics.median(per_rep_peak),
        "image_path": str(successes[-1].get("image_path", "")),
        # Always [] here — any failure raises above. Kept so the report shape is stable.
        "per_rep_failures": failures,
    }


def _install_memory_caps(applied_cap_gb: int | None) -> int:
    """Pin wired + soft memory caps before any model load.

    `applied_cap_gb` is the per-condition cap from `_resolve_cap_gb`
    (taef1=1, taef2=2, vanilla_vae=6 or 12). When provided it overrides
    the device-aware default. When None, falls back to the hardware
    ceiling clamp from `_memory_caps.install_memory_caps`.

    Returns the wired-cap (in GB) actually installed — may be lower
    than `applied_cap_gb` if the device's max_recommended_working_set
    forced a clamp. 0 means no cap was installed (non-Metal env).
    """
    import mlx.core as mx

    from mlx_taef._memory_caps import compute_safe_caps_gb, install_memory_caps

    if applied_cap_gb is None:
        installed_wired_gb, _ = install_memory_caps()
        return installed_wired_gb

    # Clamp the requested condition cap to fit the device too — same
    # reason: a 12 GB vae cap would raise on an 8 GB CI runner.
    device_wired_gb, _ = compute_safe_caps_gb()
    if device_wired_gb == 0:
        return 0  # non-Metal env
    wired_gb = min(applied_cap_gb, device_wired_gb)
    mem_gb = min(wired_gb + 2, 22)
    mx.set_wired_limit(wired_gb * 1024**3)
    mx.set_memory_limit(mem_gb * 1024**3)
    return wired_gb


def _prep_taef1(latent: Any, height: int, width: int) -> Callable[[], Any]:
    """Construct TAEF1 + unpack (UN-timed); return a thunk that decodes only.

    Model construction and the latent unpack run here, outside the timed region. The unpack is
    eval'd so it is not lazily deferred into the timed decode; the caller warms the thunk once
    (materializing the lazy mmap-backed weights and JIT-compiling the kernels) before timing a
    second, steady-state decode.
    """
    import mlx.core as mx
    from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator

    from mlx_taef.api import TAEF1

    taef = TAEF1.from_pretrained(include_encoder=False)
    unpacked_nchw = FluxLatentCreator.unpack_latents(latent, height=height, width=width)
    unpacked_nhwc = mx.transpose(unpacked_nchw, (0, 2, 3, 1))
    mx.eval(unpacked_nhwc)
    return lambda: taef.decode_image(unpacked_nhwc)


def _prep_taef2(latent: Any, height: int, width: int) -> Callable[[], Any]:
    """Construct TAEF2 + unpack (UN-timed); return a thunk that decodes only.

    TAEF2 decodes the normalized latent, so no batch-norm statistics are applied here; this is
    the same domain `LivePreviewCallback` uses by default. The unpack is forced with `mx.eval`
    during setup so it stays outside the timed region: the thunk measures the decode alone.
    """
    import mlx.core as mx

    from mlx_taef.api import TAEF2
    from mlx_taef.integrations.mflux import unpack_flux2_latent

    taef = TAEF2.from_pretrained(include_encoder=False)
    latent_h = height // 16
    latent_w = width // 16
    unpacked = unpack_flux2_latent(
        latent,
        latent_height=latent_h,
        latent_width=latent_w,
    )
    mx.eval(unpacked)
    return lambda: taef.decode_image(unpacked)


def _prep_zimage(latent: Any, height: int, width: int) -> Callable[[], Any]:
    """Construct ZImage TAEF + unpack (UN-timed); return a thunk that decodes only.

    The decode thunk returns `decode_image()` directly — it already produces uint8 NHWC.
    Do NOT pass through `_decoded_to_uint8_nhwc` (that helper is for full-VAE NCHW [-1,1]
    tensors and would transpose/renormalize uint8 into garbage).
    """
    import mlx.core as mx

    from mlx_taef import ZImage
    from mlx_taef.kernels import UnpackContext
    from mlx_taef.kernels.zimage import unpack_zimage_latent

    taef = ZImage.from_pretrained(include_encoder=False)
    ctx = UnpackContext(latent_height=height // 8, latent_width=width // 8)
    unpacked = unpack_zimage_latent(latent, ctx)
    mx.eval(unpacked)
    return lambda: taef.decode_image(unpacked)  # already uint8 NHWC (1,H,W,3)


def _prep_full_vae_zimage(latent: Any, height: int, width: int) -> Callable[[], Any]:
    """Construct full mflux Z-Image VAE + unpack (UN-timed); thunk decodes → NHWC uint8."""
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.models.z_image.latent_creator.z_image_latent_creator import ZImageLatentCreator
    from mflux.models.z_image.variants.z_image import ZImage as MfluxZImage

    model = MfluxZImage(quantize=4, model_config=ModelConfig.z_image_turbo())
    unpacked = ZImageLatentCreator.unpack_latents(latent, height, width)
    mx.eval(unpacked)
    return lambda: _decoded_to_uint8_nhwc(
        VAEUtil.decode(vae=model.vae, latent=unpacked, tiling_config=None)
    )


def _prep_full_vae_flux1(latent: Any, height: int, width: int) -> Callable[[], Any]:
    """Construct full FLUX.1 VAE + unpack (UN-timed); thunk decodes → NHWC uint8."""
    import mlx.core as mx
    from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
    from mflux.models.flux.variants.txt2img.flux import Flux1

    flux = Flux1.from_name("dev", quantize=4)
    unpacked = FluxLatentCreator.unpack_latents(latent, height=height, width=width)
    mx.eval(unpacked)
    return lambda: _decoded_to_uint8_nhwc(flux.vae.decode(unpacked))


class _ReferenceThunk:
    """A full-VAE decode thunk that also says how its reference was built.

    `reference_info` holds `family`, `quantize` (int bits, or None for bf16), `decode_mode`
    (the model's `vae.decode_mode`, or None when the VAE has no such attribute), `weight_dtypes`
    (the sorted MLX names of every dtype among the loaded VAE's parameters) and `source`:
    `full-model` when a whole mflux model was built, `vae-only` (with `repo_id`,
    `file_pattern`, the snapshot `revision` loaded, mflux's `revision_pinned` and
    `vae_files_sha256`, the streamed sha256 of each VAE file loaded) when only the VAE file was
    loaded.
    """

    def __init__(self, decode: Callable[[], Any], reference_info: dict[str, Any]) -> None:
        self._decode = decode
        self.reference_info = reference_info

    def __call__(self) -> Any:
        return self._decode()


def _weight_dtypes(vae: Any) -> list[str]:
    """The sorted names of every dtype among a VAE's parameters, such as `["bfloat16"]`."""
    from mlx.utils import tree_flatten

    return sorted(
        {str(a.dtype).removeprefix("mlx.core.") for _, a in tree_flatten(vae.parameters())}
    )


def _reference_info(
    vae: Any, *, family: str, quantize: int | None, source: str = "full-model"
) -> dict[str, Any]:
    return {
        "family": family,
        "quantize": quantize,
        "decode_mode": getattr(vae, "decode_mode", None),
        "source": source,
        "weight_dtypes": _weight_dtypes(vae),
    }


# The bf16 FLUX.2 Klein reference reads the VAE file alone. FLUX.2-klein-4B and
# FLUX.2-klein-base-4B ship the same `vae/diffusion_pytorch_model.safetensors`: both Hub
# listings give it sha256 ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04
# (read 2026-11-23), so the base-4B fixture decodes with klein-4B's file. The reference records
# the sha256 of the file it loaded, so a run shows whether that still holds. The pattern names
# the safetensors, not the whole vae/ folder, the way mflux's own VAE-only load does
# (mflux/models/lens/variants/txt2img/lens_image.py, `LensImage.__init__`, mflux 0.24.0).
_FLUX2_VAE_REPO = "black-forest-labs/FLUX.2-klein-4B"
_FLUX2_VAE_FILE_PATTERN = "vae/*.safetensors"


def _vae_safetensors(snapshot: Path) -> list[Path]:
    """The files mflux's loader reads from a snapshot's `vae/`: every *.safetensors but `._` ones.

    Read from `WeightLoader` in mflux 0.24.0; `._` files are macOS sidecars.
    """
    return sorted(
        f for f in (snapshot / "vae").glob("*.safetensors") if not f.name.startswith("._")
    )


# One member of a sharded weight set, as `<name>-00001-of-00002.safetensors`.
_SHARD_NAME = re.compile(r"(.+)-[0-9]{5}-of-([0-9]{5})\.safetensors")


def _missing_vae_files(snapshot: Path) -> str | None:
    """What stops a snapshot's `vae/` from loading; None when every file is there.

    A `*.safetensors` link whose blob is gone counts as missing, and so does a shard that a
    `*.safetensors.index.json` names and the folder does not hold. A file named as one of a
    numbered set (`<name>-00001-of-00002.safetensors`) needs every member of that set, with or
    without an index.
    """
    vae_dir = snapshot / "vae"
    needed = {f.name for f in _vae_safetensors(snapshot)}
    if not needed:
        return "it holds no vae/*.safetensors file"
    for index in sorted(vae_dir.glob("*.safetensors.index.json")):
        if index.name.startswith("._"):
            continue
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            needed.update(str(shard) for shard in weight_map.values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return f"its weight index vae/{index.name} cannot be read"
    for shard in [match for name in needed if (match := _SHARD_NAME.fullmatch(name))]:
        name, total = shard.groups()
        needed.update(f"{name}-{i:05d}-of-{total}.safetensors" for i in range(1, int(total) + 1))
    missing = sorted(name for name in needed if not (vae_dir / name).is_file())
    return f"missing from vae/: {', '.join(missing)}" if missing else None


def _pinned_vae_snapshot(repo_id: str) -> Path:
    """The local Hugging Face cache folder of `repo_id` at the commit mflux pins.

    Only that folder counts: not another snapshot of the repo, not a folder of the same name in
    the working directory. Nothing is downloaded. A repo without a pin, or a snapshot whose VAE
    files are not all there, raises `TaefError`; the second names the command that fetches them.
    """
    import huggingface_hub.constants as hf_constants
    from mflux.models.common.resolution.model_revisions import ModelRevisions

    pinned = ModelRevisions.get(repo_id)
    if pinned is None:
        raise TaefError(f"mflux pins no revision for {repo_id!r}; no VAE-only reference")
    snapshot = (
        Path(hf_constants.HF_HUB_CACHE)
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
        / pinned
    )
    problem = _missing_vae_files(snapshot)
    if problem is not None:
        raise TaefError(
            f"the VAE of {repo_id!r} at mflux's pinned revision {pinned} is not complete in the "
            f"local Hugging Face cache ({snapshot}): {problem}. The VAE-only reference never "
            f"downloads; fetch it first:\n"
            f'  hf download {repo_id} --revision {pinned} --include "vae/*"'
        )
    return snapshot


def _load_flux2_vae_only(
    *, include_encoder: bool = True, hash_files: bool = True
) -> tuple[Any, dict[str, Any]]:
    """Build a bf16 Flux2VAE from the Klein 4B VAE file alone, as mflux's Lens does.

    No transformer, no text encoder, and the low-memory strip decode `Flux2Klein` also sets.
    mflux's pinned snapshot must already be in the local cache (`_pinned_vae_snapshot`): this
    never downloads. The facts returned describe the bytes loaded: the snapshot revision,
    mflux's pin and each VAE file's sha256.

    `include_encoder=False` leaves out the two parts only an encode uses, `encoder` and
    `quant_conv`, before anything is evaluated: neither their initial arrays nor the file's ever
    take memory. `hash_files=False` leaves `vae_files_sha256` out, for a caller that measures
    this process and hashes the files afterwards.
    """
    import mlx.core as mx
    from mflux.models.common.resolution.model_revisions import ModelRevisions
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.flux2.model.flux2_vae import vae as flux2_vae_module
    from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

    vae_component = next(c for c in Flux2KleinWeightDefinition.get_components() if c.name == "vae")
    from scripts.compare_vae_values import sha256_file

    root = _pinned_vae_snapshot(_FLUX2_VAE_REPO)
    vae_weights = WeightLoader.load_single_local(component=vae_component, root_path=root)
    vae = flux2_vae_module.Flux2VAE()
    if not include_encoder:
        # The applier skips the file's arrays for parts the model does not have.
        del vae.encoder, vae.quant_conv
    vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    WeightApplier.apply_and_quantize_single(vae_weights, vae, vae_component, None)
    mx.eval(vae.parameters())
    facts: dict[str, Any] = {
        "revision": root.name,
        "revision_pinned": ModelRevisions.get(_FLUX2_VAE_REPO),
    }
    if hash_files:
        facts["vae_files_sha256"] = {
            f.relative_to(root).as_posix(): sha256_file(f) for f in _vae_safetensors(root)
        }
    return vae, facts


def _prep_full_vae_flux2(
    latent: Any,
    height: int,
    width: int,
    *,
    quantize: int | None = 4,
    include_encoder: bool = True,
    hash_files: bool = True,
) -> _ReferenceThunk:
    """Construct full FLUX.2 Klein VAE + unpack (UN-timed); thunk decodes → NHWC uint8.

    `quantize` is the reference's weight precision. None (bf16) loads only the VAE file of
    `black-forest-labs/FLUX.2-klein-4B`, which must already be in the local cache; 4 or 8
    build `Flux2Klein` at that precision, which also reaches the VAE's attention Linear layers.
    The default 4 is the precision the committed fixture was scored at. `include_encoder` and
    `hash_files` go to `_load_flux2_vae_only`, so they apply to the bf16 reference alone.
    """
    import mlx.core as mx

    if quantize is None:
        vae, facts = _load_flux2_vae_only(include_encoder=include_encoder, hash_files=hash_files)
        info = _reference_info(vae, family="flux2-klein", quantize=None, source="vae-only")
        info["repo_id"] = _FLUX2_VAE_REPO
        info["file_pattern"] = _FLUX2_VAE_FILE_PATTERN
        info.update(facts)
    else:
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

        flux = Flux2Klein(quantize=quantize, model_config=ModelConfig.flux2_klein_base_4b())
        vae = flux.vae
        info = _reference_info(vae, family="flux2-klein", quantize=quantize)
    latent_h = height // 16
    latent_w = width // 16
    packed_nchw = latent.reshape(latent.shape[0], latent_h, latent_w, latent.shape[-1]).transpose(
        0, 3, 1, 2
    )
    mx.eval(packed_nchw)
    return _ReferenceThunk(
        lambda: _decoded_to_uint8_nhwc(vae.decode_packed_latents(packed_nchw)), info
    )


# The latent family a FLUX 3 capture records (scripts/_capture_latent.py) -> the mflux
# ModelConfig factory of the checkpoint that made it. Exact match only: Base and the distilled
# checkpoint load different transformers, and a wrong guess would still decode.
_FLUX3_MODEL_CONFIGS = {
    "flux3-image-klein": "flux3_image_klein",
    "flux3-image-klein-base": "flux3_image_klein_base",
}


# The FLUX 3 VAE-only reference reads the `vae/` safetensors of the family's own checkpoint
# (the ModelConfig's `model_name`), from the local Hugging Face cache at mflux's pinned commit.
_FLUX3_VAE_FILE_PATTERN = "vae/*.safetensors"
_FLUX3_SOURCES = ("vae-only", "full-model")


def _load_flux3_vae_only(family: str) -> tuple[Any, dict[str, Any]]:
    """Build a bf16 Flux2VAE from a FLUX 3 Image Klein checkpoint's VAE files alone.

    The same VAE `Flux3Initializer` builds (mflux 0.24.0, flux3_initializer.py
    `_init_models` / `_apply_weights`): class `Flux2VAE`, the low-memory strip decode, the
    weight definition's `vae` component for this family, no quantization. No transformer, no
    text encoder. mflux's pinned snapshot must already be in the local cache
    (`_pinned_vae_snapshot`): this never downloads. Returns the VAE and the facts of the bytes
    loaded: repo, snapshot revision, mflux's pin, each VAE file's sha256.
    """
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.resolution.model_revisions import ModelRevisions
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.flux2.model.flux2_vae import vae as flux2_vae_module
    from mflux.models.flux3.flux3_initializer import Flux3Initializer

    from scripts.compare_vae_values import sha256_file

    config_name = _FLUX3_MODEL_CONFIGS.get(family)
    if config_name is None:
        raise TaefError(
            f"unknown FLUX 3 latent family {family!r}; expected one of {sorted(_FLUX3_MODEL_CONFIGS)}"
        )
    model_config = getattr(ModelConfig, config_name)()
    repo_id = model_config.model_name
    definition = Flux3Initializer.weight_definition(model_config)
    vae_component = next(c for c in definition.get_components() if c.name == "vae")
    root = _pinned_vae_snapshot(repo_id)
    vae_weights = WeightLoader.load_single_local(component=vae_component, root_path=root)
    vae = flux2_vae_module.Flux2VAE()
    vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    WeightApplier.apply_and_quantize_single(vae_weights, vae, vae_component, None)
    mx.eval(vae.parameters())
    facts = {
        "repo_id": repo_id,
        "file_pattern": _FLUX3_VAE_FILE_PATTERN,
        "revision": root.name,
        "revision_pinned": ModelRevisions.get(repo_id),
        "vae_files_sha256": {
            f.relative_to(root).as_posix(): sha256_file(f) for f in _vae_safetensors(root)
        },
    }
    return vae, facts


def _prep_full_vae_flux3(
    latent: Any,
    height: int,
    width: int,
    *,
    family: str,
    quantize: int | None,
    source: str = "full-model",
) -> _ReferenceThunk:
    """Construct the full FLUX 3 Image Klein VAE + unpack (UN-timed); thunk decodes → NHWC uint8.

    `source="full-model"` builds `Flux3Klein` with the family's own ModelConfig at the capture's
    weight precision (`quantize` also reaches the VAE's attention Linear layers).
    `source="vae-only"` builds the same bf16 VAE from the checkpoint's `vae/` files alone
    (`_load_flux3_vae_only`); a quantized reference is refused there. Both unpack the tokens
    with mflux's `Flux3LatentCreator.unpack_latents` and decode with `vae.decode_packed_latents`,
    the path mflux's own `decode_tokens` takes (flux3_latent_creator.py:61-66).
    """
    import mlx.core as mx
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    if source not in _FLUX3_SOURCES:
        raise TaefError(
            f"unknown FLUX 3 reference source {source!r}; expected one of {_FLUX3_SOURCES}"
        )
    config_name = _FLUX3_MODEL_CONFIGS.get(family)
    if config_name is None:
        raise TaefError(
            f"unknown FLUX 3 latent family {family!r}; expected one of {sorted(_FLUX3_MODEL_CONFIGS)}"
        )
    if source == "vae-only":
        if quantize is not None:
            raise TaefError(
                f"a vae-only FLUX 3 reference is bf16 only, not {quantize} bits; "
                "use the full-model reference for a quantized capture"
            )
        vae, facts = _load_flux3_vae_only(family)
        info = _reference_info(vae, family=family, quantize=None, source="vae-only")
        info.update(facts)
    else:
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein

        flux = Flux3Klein(quantize=quantize, model_config=getattr(ModelConfig, config_name)())
        vae = flux.vae
        info = _reference_info(vae, family=family, quantize=quantize)
    unpacked = Flux3LatentCreator.unpack_latents(latent, height, width)
    mx.eval(unpacked)
    return _ReferenceThunk(
        lambda: _decoded_to_uint8_nhwc(vae.decode_packed_latents(unpacked)), info
    )


def _decoded_to_uint8_nhwc(decoded: Any) -> Any:
    """Denormalize [-1, 1] to [0, 1], transpose to NHWC, scale by 255, cast to uint8."""
    import mlx.core as mx

    # decoded may be (B, 3, 1, H, W) for flux1 or (B, 3, H, W) for flux2.
    if decoded.ndim == 5:
        decoded = mx.squeeze(decoded, axis=2)
    normalized = mx.clip(decoded / 2.0 + 0.5, 0.0, 1.0)
    nhwc = mx.transpose(normalized, (0, 2, 3, 1))
    # Truncating cast, as TAEF's decode_image does and every published record was made with.
    return (nhwc * 255.0).astype(mx.uint8)


def _save_webp(image_uint8_nhwc: Any, target: Path) -> None:
    """Write a single-image batch as a webp."""
    import numpy as np
    from PIL import Image

    target.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(image_uint8_nhwc[0])
    Image.fromarray(arr).save(target, "WEBP", quality=92)


def _worker_main(args: argparse.Namespace) -> int:
    """Run one (condition, rep) inside this subprocess. Emit sentinel.

    Installs the same active-plus-cache memory watchdog the live-scenario worker path uses
    (scripts.run_showcase._install_live_watchdog) around model construction + decode, so
    a rep that would otherwise page-storm the machine aborts with an honest artifact
    (see _watchdog_abort_path) and a nonzero exit instead of risking a kernel panic.
    Deferred import: run_showcase.py imports this module at its own top level, so
    importing it back at bench_decode's module level would cycle.
    """
    # Drop any stale abort artifact from a prior rep at this save-to path before doing any
    # real work — otherwise a THIS-rep crash unrelated to the watchdog would be misreported
    # by _run_one_rep as "watchdog aborted" just because the file happens to still exist.
    _watchdog_abort_path(args.save_to).unlink(missing_ok=True)
    installed_cap_gb = _install_memory_caps(args.applied_cap_gb)

    from scripts.run_showcase import _install_live_watchdog

    watchdog = _install_live_watchdog(
        _watchdog_abort_path(args.save_to),
        f"{args.condition}_rep{args.rep}",
        wall_budget_s=_worker_wall_budget_s(args.condition),
        cache_limit_bytes=_BENCH_CACHE_LIMIT_BYTES,
    )
    try:
        import mlx.core as mx

        arrays = mx.load(str(args.latent))
        latent = arrays["latent"]
        height = int(arrays["height"].item())
        width = int(arrays["width"].item())

        # Setup (UN-timed): construct the model + unpack the latent.
        if args.condition == "taef1":
            decode_fn = _prep_taef1(latent, height, width)
        elif args.condition == "taef2":
            decode_fn = _prep_taef2(latent, height, width)
        elif args.condition == "zimage":
            decode_fn = _prep_zimage(latent, height, width)
        elif args.condition == "vanilla_vae":
            if args.flux_variant == "flux1-dev":
                decode_fn = _prep_full_vae_flux1(latent, height, width)
            elif args.flux_variant == "flux2-klein-base-4b":
                decode_fn = _prep_full_vae_flux2(latent, height, width)
            elif args.flux_variant == "z-image-turbo":
                decode_fn = _prep_full_vae_zimage(latent, height, width)
            else:  # pragma: no cover
                raise TaefError(f"unknown flux_variant: {args.flux_variant!r}")
        else:  # pragma: no cover
            raise TaefError(f"unknown condition: {args.condition!r}")

        image, elapsed_s, peak_gb = _measure_steady_state(decode_fn)

        _save_webp(image, args.save_to)
    finally:
        watchdog.stop()

    print(
        _emit_sentinel(
            {
                "condition": args.condition,
                "rep": args.rep,
                "status": "ok",
                "elapsed_s": elapsed_s,
                "peak_memory_gb": peak_gb,
                "image_path": _repo_relative(args.save_to),
                "requested_cap_gb": args.applied_cap_gb,
                "installed_cap_gb": installed_cap_gb,
                "watchdog": watchdog.policy,
                "watchdog_observed": watchdog.observed,
            }
        )
    )
    return 0


def _measure_steady_state(decode_fn: Callable[[], Any]) -> tuple[Any, float, float]:
    """Warm once, then time and measure the second decode in steady state."""
    import mlx.core as mx

    mx.eval(decode_fn())
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    image = decode_fn()
    mx.eval(image)
    elapsed_s = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / 1024**3
    return image, elapsed_s, peak_gb


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Dispatches to worker or orchestrator based on --worker-mode."""
    parser = _build_argparser()
    args = parser.parse_args(argv)
    if args.worker_mode:
        return _worker_main(args)
    result = _run_orchestrator(
        latent_path=args.latent,
        condition=args.condition,
        reps=args.reps,
        save_dir=args.save_dir,
        flux_variant=args.flux_variant,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
