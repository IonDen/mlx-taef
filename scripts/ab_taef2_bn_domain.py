"""A/B: which latent domain does TAEF2 expect — batch-norm inverse applied, or not?

mflux hands the live-preview callback the *normalized* FLUX.2 Klein or FLUX 3 Image Klein latent
(both pack it the same way). The full Flux2VAE applies the batch-norm inverse
(`latent * sqrt(var + eps) + mean`) before decoding. This script decodes each captured latent
three ways and scores the two TAEF2 readings against the full VAE:

- `vanilla_vae`  — mflux's full VAE (the reference image).
- `bn_inverse`   — TAEF2 on the denormalized latent (`auto_bn=True`; the default up to v0.8.1).
- `identity`     — TAEF2 on the normalized latent as-is (no `auto_bn`; the default since v0.8.2).

The reference follows the `family` the capture wrote into the latent file: a FLUX 3 family uses
that checkpoint's VAE; a file whose header metadata is empty (the committed FLUX.2 Klein fixture)
or names `flux2-klein` keeps the FLUX.2 Klein base 4B reference; metadata without a family is
refused. `--reference-quantize {4,8,bf16}` sets the reference's weight precision (default: 4 bits
for FLUX.2 Klein, the capture's own precision for FLUX 3), and the reference unit records the
family, precision, VAE decode mode and source it actually ran with. A bf16 reference loads only
the VAE files and records `source: vae-only`: for FLUX.2 Klein the file in
`black-forest-labs/FLUX.2-klein-4B` (`vae/*.safetensors`, the same file the base 4B checkpoint
ships), for FLUX 3 the checkpoint's own `vae/*` files. Those files must already be in the local
Hugging Face cache at the commit mflux pins: such a reference never downloads, and when a file is
missing the error names the `hf download` command that fetches it. A quantized reference builds
the whole mflux model (`Flux3Klein` with the checkpoint's config for FLUX 3) and records
`source: full-model`; `--flux3-reference full-model` builds the whole FLUX 3 model at bf16 too.

Every unit writes its PNG and result JSON the moment it finishes. A re-run reuses a unit only
when its result is `ok` for this latent and was measured by the same git commit, mflux and MLX
with the same uncommitted changes (both trees clean, or the same changed content), and when its
image is the one the result recorded (`image_sha256`). It reuses the reference unit only when its
recorded precision and source are the ones this run's flags resolve to; the report's `rerun`
names every unit decoded again and why. Images are PNG so no codec sits between the decoders and
the scores. Every result JSON carries the evidence record: MLX, mflux
and mlx-taef versions, hardware, UTC date, git commit, and the dirty flag with the dirty files and
a digest of their content.

One model per (latent, condition) subprocess; results are keyed on the latent's sha256, so
pointing the script at a different latent never re-scores another latent's images. Several
`--latent` files are measured in turn, each scored and published on its own; a latent stops at
its first failed unit, the next latent still runs, and the exit code is nonzero if any failed.

Wall clock (M1 Max, warm HF cache), FLUX.2 Klein at 4 bits: a few seconds per unit (mflux
materializes only the VAE), plus ~20 s of scoring. With bf16 references built from the VAE files
alone (2026-12-11, MLX 0.32.5, mflux 0.24.0), the FLUX.2 Klein reference unit took 1.7 s. For one
FLUX 3 Image Klein latent the reference unit took 2.3 s and peaked at about 2 GiB of MLX memory
(active plus cache), and each TAEF2 unit took about 0.4 s. That whole run, both latents scored,
took about 10 s. LPIPS needs the `fixtures` dependency group; a missing or failing scorer is
recorded in `lpips_note` and the verdict falls back to SSIM.

Usage:
    uv run python scripts/ab_taef2_bn_domain.py --out-dir _artifacts/ab_taef2_bn_domain
        --latent tests/fixtures/showcase_latents/flux2_klein_base_4b.safetensors
    uv run python scripts/ab_taef2_bn_domain.py --out-dir _artifacts/ab_taef2_bn_domain
        --latent tests/fixtures/showcase_latents/flux2_klein_base_4b.safetensors
        --latent _artifacts/flux3/flux3_image_klein.safetensors
    # bf16 FLUX.2 Klein reference: needs only the FLUX.2-klein-4B VAE file, already downloaded
    uv run python scripts/ab_taef2_bn_domain.py --out-dir _artifacts/ab_taef2_bn_domain
        --latent tests/fixtures/showcase_latents/flux2_klein_base_4b.safetensors
        --reference-quantize bf16
"""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mlx_taef.errors import TaefError  # noqa: E402  (after sys.path tweak)

CONDITIONS = ("vanilla_vae", "bn_inverse", "identity")
_TAEF2_CONDITIONS = ("bn_inverse", "identity")
_WORKER_TIMEOUT_S = {"vanilla_vae": 1500, "bn_inverse": 300, "identity": 300}
# Every worker bounds MLX's retained-buffer pool through the watchdog, which counts the pool
# toward its ceiling and records the bound. Every full-VAE arm runs under the same limits, the one
# that builds the whole FLUX 3 model (`--flux3-reference full-model`) included: a 12 GB wired cap,
# the bound below, and the watchdog's ceiling.
# Peaks in the committed records (`_artifacts/ab_taef2_bn_domain/`), full-VAE arms:
# - active plus cache (`watchdog_observed`), bf16, 512x512: FLUX.2 Klein from its VAE file 1.75 and
#   1.81 GiB, FLUX 3 from its VAE files 2.07 GiB, FLUX 3 from the whole model 1.69 GiB;
# - active alone (`process_peak_memory_gb`), FLUX.2 Klein model at 4 bits: 1.889 GiB at 512x512,
#   2.555 GiB at 768x512.
# So 6 GiB holds a decode's freed transients with room to spare. The TAEF2 arms need far less:
# 0.59 GiB active plus cache at 512x512, 0.83 GiB active at 768x512.
_CACHE_LIMIT_BYTES = {
    "vanilla_vae": 6 * 1024**3,
    "bn_inverse": 2 * 1024**3,
    "identity": 2 * 1024**3,
}
# A winner has to lead by more than run-to-run and fixture noise on SSIM, and must not lose on
# LPIPS. Both TAEF2 readings differ by a ~1.8x per-channel scale, so a real effect is far larger.
_SSIM_MARGIN = 0.02


def _unit_result_path(out_dir: Path, latent_stem: str, condition: str) -> Path:
    return out_dir / f"{latent_stem}.{condition}.json"


def _unit_image_path(out_dir: Path, latent_stem: str, condition: str) -> Path:
    return out_dir / f"{latent_stem}.{condition}.png"


def _cache_limit_bytes(condition: str) -> int:
    return _CACHE_LIMIT_BYTES[condition]


def _install_worker_limits(condition: str) -> int:
    """Pin the wired/soft memory caps; return the wired cap in GB.

    The cache bound is installed by the watchdog (`_worker_main` hands it the condition's
    value), so it is recorded in the abort artifact alongside the ceiling it feeds into.
    """
    from scripts import bench_decode

    bench_condition = "vanilla_vae" if condition == "vanilla_vae" else "taef2"
    return bench_decode._install_memory_caps(
        bench_decode._resolve_cap_gb(condition=bench_condition)
    )


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


# A finished unit is reused only when it was measured by the same code: same commit, same mflux,
# same MLX, same uncommitted changes (`_source_state`). Anything else (including a result that
# predates these fields) is measured again.
_FRESHNESS_KEYS = ("git_commit", "mflux", "mlx")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ReferenceRequest:
    """The full-VAE reference a run asks for: the latent plus the two reference flags."""

    latent: Path
    reference_quantize: str | None
    flux3_reference: str | None


def _requested_reference(request: _ReferenceRequest) -> dict[str, Any]:
    """The `quantize` and `source` the reference worker records for this request.

    Read from the latent's header and the flags; nothing is built or loaded. `quantize` is the
    bit width, None for bf16. The same choice `_full_vae_reference` makes: FLUX.2 Klein's source follows its precision
    (bf16 loads only the VAE file) and ignores `--flux3-reference`; FLUX 3's is the flag, else
    `vae-only` at bf16 and `full-model` when quantized. A latent the worker would refuse raises
    the same `TaefError`.
    """
    from scripts import bench_decode

    metadata = _latent_metadata(request.latent)
    name = request.latent.name
    if not metadata:
        family = _FLUX2_FAMILY
    elif "family" not in metadata:
        raise TaefError(f"{name} has capture metadata but no latent family; no full-VAE reference")
    else:
        family = metadata["family"]
    if family == _FLUX2_FAMILY:
        default_label = _FLUX2_DEFAULT_REFERENCE_QUANTIZE
    elif family in bench_decode._FLUX3_MODEL_CONFIGS:
        default_label = metadata.get("quantize", "bf16")
    else:
        raise TaefError(f"no full-VAE reference for latent family {family!r} in {name}")
    quantize = request.reference_quantize
    label = quantize if quantize is not None else default_label
    if label not in _QUANTIZE_LABELS:
        raise TaefError(f"unknown quantize {label!r} for the reference of {name}")
    bits = _QUANTIZE_LABELS[label]
    if family == _FLUX2_FAMILY:
        source = "vae-only" if bits is None else "full-model"
    else:
        source = request.flux3_reference or ("vae-only" if bits is None else "full-model")
    return {"quantize": bits, "source": source}


def _quantize_label(bits: Any) -> str:
    return "bf16" if bits is None else str(bits)


def _reference_change(recorded: dict[str, Any], requested: dict[str, Any]) -> str | None:
    """Name how the recorded reference differs from the requested one; None when it does not.

    `reference 4 -> bf16` (precision), `reference full-model -> vae-only` (source), or both.
    bf16 is recorded as `null`, so a missing key is told apart from it.
    """
    changes = []
    if "quantize" not in recorded:
        changes.append(f"unrecorded -> {_quantize_label(requested['quantize'])}")
    elif recorded["quantize"] != requested["quantize"]:
        old, new = _quantize_label(recorded["quantize"]), _quantize_label(requested["quantize"])
        changes.append(f"{old} -> {new}")
    if recorded.get("source", "unrecorded") != requested["source"]:
        changes.append(f"{recorded.get('source', 'unrecorded')} -> {requested['source']}")
    return "reference " + ", ".join(changes) if changes else None


def _source_state(environment: dict[str, Any]) -> str | None:
    """One value for the source a record was measured with; None when it cannot be known.

    `clean`, or `uncommitted <digest>`. A dirty record without a digest (older records, an
    unreadable file) and an environment without git are unknown, never clean.
    """
    if environment.get("git_commit") is None:
        return None
    dirty, digest = environment.get("git_dirty"), environment.get("git_dirty_digest")
    if dirty is False:
        return "clean"
    if dirty is True and digest is not None:
        return f"uncommitted {digest}"
    return None


def _rerun_reason(
    out_dir: Path,
    latent_stem: str,
    condition: str,
    *,
    latent_sha256: str,
    current: dict[str, Any],
    reference: _ReferenceRequest | None = None,
) -> str | None:
    """Why `condition` must run (again) in `out_dir`; None when its result can be reused.

    Reuse needs the same commit, mflux and MLX, and the same source: both trees clean, or both
    with the same uncommitted content (`_source_state`). It also needs the image the result was
    written with: a result without `image_sha256`, or with another digest than the image file
    has, runs again, and so does one whose image cannot be read.

    With `reference`, a `vanilla_vae` result is reused only when it records a reference with the
    precision and source this request resolves to.
    """
    path = _unit_result_path(out_dir, latent_stem, condition)
    if not path.exists():
        return "no result"
    try:
        result = json.loads(path.read_text())
    except json.JSONDecodeError:
        return "unreadable result"
    if result.get("status") != "ok":
        return f"status {result.get('status')!r}"
    if result.get("latent_sha256") != latent_sha256:
        return "result is for a different latent"
    image_path = _unit_image_path(out_dir, latent_stem, condition)
    if not image_path.exists():
        return "image missing"
    try:
        recorded_image, image = result.get("image_sha256"), _sha256(image_path)
    except OSError:
        return "image unreadable"
    if recorded_image != image:
        return f"image sha256 {recorded_image or 'unrecorded'} -> {image}"
    recorded = result.get("environment") or {}
    stale = [
        f"{key} {recorded.get(key)} -> {current.get(key)}"
        for key in _FRESHNESS_KEYS
        if recorded.get(key) != current.get(key)
    ]
    old_state, new_state = _source_state(recorded), _source_state(current)
    if old_state is None or old_state != new_state:
        stale.append(f"source {old_state or 'unknown'} -> {new_state or 'unknown'}")
    if stale:
        return "measured with " + ", ".join(stale)
    if condition == "vanilla_vae" and reference is not None:
        if not result.get("reference"):
            return "reference unrecorded"
        try:
            requested = _requested_reference(reference)
        except TaefError as exc:
            return f"reference not resolved: {exc}"
        return _reference_change(result["reference"], requested)
    return None


def _unreadable_source(units: dict[str, dict[str, Any]]) -> list[str]:
    """The units whose commit is known but whose source state is not.

    Two such units may have run different code, and nothing in their records would show it.
    """
    environments = {condition: unit.get("environment") or {} for condition, unit in units.items()}
    return [
        condition
        for condition, environment in environments.items()
        if environment.get("git_commit") is not None and _source_state(environment) is None
    ]


def _mixed_code(units: dict[str, dict[str, Any]]) -> str | None:
    """What each unit was measured with, when the units disagree; None when they all agree.

    The units' records are compared with each other: commit, mflux, MLX and source state. Units
    that all ran without git agree: there is nothing to tell them apart.
    """
    measured_with = {}
    for condition, unit in units.items():
        environment = unit.get("environment") or {}
        facts = [f"{key} {environment.get(key)}" for key in _FRESHNESS_KEYS]
        facts.append(f"source {_source_state(environment) or 'unknown'}")
        measured_with[condition] = ", ".join(facts)
    if len(set(measured_with.values())) == 1:
        return None
    return "; ".join(f"{condition}: {facts}" for condition, facts in measured_with.items())


def _pending_units(
    out_dir: Path,
    latent_stem: str,
    *,
    latent_sha256: str,
    current: dict[str, Any],
    reference: _ReferenceRequest | None = None,
) -> list[str]:
    """Conditions still to run: no fresh `ok` result with its own image for this exact latent.

    With `reference`, a reference unit built at another precision or source is still to run.
    """
    return [
        condition
        for condition in CONDITIONS
        if _rerun_reason(
            out_dir,
            latent_stem,
            condition,
            latent_sha256=latent_sha256,
            current=current,
            reference=reference,
        )
        is not None
    ]


def _unpack_for(
    condition: str, latent: Any, height: int, width: int, bn_mean: Any, bn_var: Any
) -> Any:
    """Unpack the packed FLUX.2 latent into the domain `condition` names."""
    from mlx_taef.integrations.mflux import unpack_flux2_latent

    if condition not in _TAEF2_CONDITIONS:
        raise TaefError(f"not a TAEF2 condition: {condition!r}")
    use_stats = condition == "bn_inverse"
    return unpack_flux2_latent(
        latent,
        latent_height=height // 16,
        latent_width=width // 16,
        bn_mean=bn_mean if use_stats else None,
        bn_var=bn_var if use_stats else None,
    )


def _verdict(scores: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    """Pick the domain the scores support, or `inconclusive`.

    SSIM is higher-is-better, LPIPS lower-is-better. A winner must lead SSIM by `_SSIM_MARGIN`
    and, when LPIPS is available for both, must not be worse on it.
    """
    a, b = scores["bn_inverse"], scores["identity"]
    ssim_a, ssim_b = a["ssim"], b["ssim"]
    if ssim_a is None or ssim_b is None:
        return {"winner": "inconclusive", "reason": "missing SSIM"}
    gap = ssim_a - ssim_b
    if abs(gap) < _SSIM_MARGIN:
        return {"winner": "inconclusive", "reason": f"SSIM gap {gap:+.4f} inside the margin"}
    leader, trailer = ("bn_inverse", "identity") if gap > 0 else ("identity", "bn_inverse")
    lp_leader, lp_trailer = scores[leader]["lpips"], scores[trailer]["lpips"]
    if lp_leader is not None and lp_trailer is not None and lp_leader > lp_trailer:
        return {
            "winner": "inconclusive",
            "reason": f"SSIM favours {leader} but LPIPS favours {trailer}",
        }
    basis = "SSIM and LPIPS" if lp_leader is not None and lp_trailer is not None else "SSIM only"
    return {"winner": leader, "reason": f"{leader} leads on {basis} (SSIM gap {abs(gap):.4f})"}


def _latent_metadata(path: Path) -> dict[str, str]:
    """The string metadata in a safetensors file's header; `{}` when it has none.

    Reads only the header (8-byte little-endian length, then JSON), so no tensor is loaded. The
    committed FLUX.2 Klein fixture's header has `"__metadata__": null`.
    """
    with path.open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(size))
    return dict(header.get("__metadata__") or {})


# The committed FLUX.2 Klein fixture predates the `family` field; its reference has always been
# FLUX.2 Klein base 4B at 4 bits (`_prep_full_vae_flux2`'s default).
_FLUX2_FAMILY = "flux2-klein"
_FLUX2_DEFAULT_REFERENCE_QUANTIZE = "4"
_QUANTIZE_LABELS: dict[str, int | None] = {"bf16": None, "8": 8, "4": 4}


def _full_vae_reference(
    path: Path,
    latent: Any,
    height: int,
    width: int,
    *,
    reference_quantize: str | None,
    flux3_reference: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Pick the full-VAE reference from the latent file's family; return its thunk and record.

    Header metadata that is null or empty (the committed fixture) or names `flux2-klein` keeps
    the FLUX.2 Klein reference; a FLUX 3 family builds `Flux3Klein`. Metadata without a family
    (flux1, krea2, z-image captures) and any unknown family raise before a model is built.
    Precision: `reference_quantize` when given, else 4 bits for FLUX.2 Klein and the capture's
    recorded precision (bf16 when it names none) for FLUX 3. The record is the prep's own
    `reference_info` (family, quantize, decode mode, source), never rebuilt here. A bf16 FLUX.2
    Klein reference needs only the FLUX.2-klein-4B VAE file. A FLUX 3 reference is built from
    `flux3_reference` (`vae-only`: the checkpoint's VAE files alone; `full-model`: the whole
    `Flux3Klein`); unset, it is `vae-only` at bf16 and `full-model` for a quantized reference.
    The FLUX.2 Klein reference ignores it.
    """
    from scripts import bench_decode

    metadata = _latent_metadata(path)
    if not metadata:
        family = _FLUX2_FAMILY
    elif "family" not in metadata:
        raise TaefError(
            f"{path.name} has capture metadata but no latent family; no full-VAE reference"
        )
    else:
        family = metadata["family"]
    if family == _FLUX2_FAMILY:
        default_label = _FLUX2_DEFAULT_REFERENCE_QUANTIZE
    elif family in bench_decode._FLUX3_MODEL_CONFIGS:
        default_label = metadata.get("quantize", "bf16")
    else:
        raise TaefError(f"no full-VAE reference for latent family {family!r} in {path.name}")
    label = reference_quantize if reference_quantize is not None else default_label
    if label not in _QUANTIZE_LABELS:
        raise TaefError(f"unknown quantize {label!r} for the reference of {path.name}")
    bits = _QUANTIZE_LABELS[label]
    if family == _FLUX2_FAMILY:
        thunk = bench_decode._prep_full_vae_flux2(latent, height, width, quantize=bits)
    else:
        source = flux3_reference or ("vae-only" if bits is None else "full-model")
        thunk = bench_decode._prep_full_vae_flux3(
            latent, height, width, family=family, quantize=bits, source=source
        )
    return thunk, dict(thunk.reference_info)


def _save_png(image_uint8_nhwc: Any, target: Path) -> None:
    import numpy as np
    from PIL import Image

    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)  # an image that cannot be opened is replaced, not written over
    Image.fromarray(np.array(image_uint8_nhwc[0])).save(target, "PNG")


def _worker_main(args: argparse.Namespace) -> int:
    """Decode one condition in this process; write the PNG and result JSON; exit."""
    from scripts.run_showcase import _install_live_watchdog

    condition: str = args.worker
    stem = args.latent.stem
    result_path = _unit_result_path(args.out_dir, stem, condition)
    image_path = _unit_image_path(args.out_dir, stem, condition)
    abort_path = args.out_dir / f"{stem}.{condition}.abort.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    abort_path.unlink(missing_ok=True)
    # Read before the decode: a file edited while this unit runs is not what it measured. The
    # module with the unpack and batch-norm step, the one that finds the weights, the one that
    # converts them and the one that sets the limits and builds the full-VAE reference are loaded
    # first, so that an edit to them after this reading does not reach the decode. Loading them
    # allocates no MLX memory.
    import mlx_taef.convert
    import mlx_taef.download
    import mlx_taef.integrations.mflux  # noqa: F401
    import scripts.bench_decode  # noqa: F401

    environment = _environment()

    installed_cap_gb = _install_worker_limits(condition)

    import mlx.core as mx

    watchdog = _install_live_watchdog(
        abort_path,
        f"ab_{condition}",
        wall_budget_s=_WORKER_TIMEOUT_S[condition] - 30.0,
        cache_limit_bytes=_cache_limit_bytes(condition),
    )
    started = time.perf_counter()
    reference: dict[str, Any] | None = None
    try:
        arrays = mx.load(str(args.latent))
        latent = arrays["latent"]
        height = int(arrays["height"].item())
        width = int(arrays["width"].item())
        if condition == "vanilla_vae":
            decode, reference = _full_vae_reference(
                args.latent,
                latent,
                height,
                width,
                reference_quantize=args.reference_quantize,
                flux3_reference=args.flux3_reference,
            )
            image = decode()
        else:
            from mlx_taef.api import TAEF2

            bn_mean, bn_var = arrays.get("bn_mean"), arrays.get("bn_var")
            if bn_mean is None or bn_var is None:
                raise TaefError("the latent file carries no bn_mean/bn_var; cannot run the A/B")
            taef = TAEF2.from_pretrained(include_encoder=False)
            image = taef.decode_image(
                _unpack_for(condition, latent, height, width, bn_mean, bn_var)
            )
        mx.eval(image)
        _save_png(image, image_path)
        peak_gb = mx.get_peak_memory() / 1024**3
    finally:
        watchdog.stop()

    result: dict[str, Any] = {
        "status": "ok",
        "condition": condition,
        "latent": args.latent.name,
        "latent_sha256": _sha256(args.latent),
        "height": height,
        "width": width,
    }
    if reference is not None:
        result["reference"] = reference
    result["latent_metadata"] = _latent_metadata(args.latent)
    result["environment"] = environment
    result_path.write_text(
        json.dumps(
            {
                **result,
                "image": image_path.name,
                "image_sha256": _sha256(image_path),
                # Whole-unit wall clock and whole-process peak (load + decode + PNG write); the
                # decode-only figures live in the showcase report.
                "unit_wall_s": round(time.perf_counter() - started, 3),
                "process_peak_memory_gb": round(peak_gb, 3),
                "installed_cap_gb": installed_cap_gb,
                "watchdog": watchdog.policy,
                "watchdog_observed": watchdog.observed,
            },
            indent=2,
        )
    )
    return 0


def _image_stats(ref: Path, cand: Path) -> dict[str, Any]:
    """Mean absolute error and per-channel mean shift vs the reference, in 0-255 units."""
    import numpy as np
    from PIL import Image

    r = np.asarray(Image.open(ref).convert("RGB"), dtype=np.float32)
    c = np.asarray(Image.open(cand).convert("RGB"), dtype=np.float32)
    return {
        "mae_255": round(float(np.abs(r - c).mean()), 3),
        "mean_rgb_shift_255": [
            round(float(v), 3) for v in (c.mean(axis=(0, 1)) - r.mean(axis=(0, 1)))
        ],
    }


def _score(out_dir: Path, stem: str, *, with_lpips: bool) -> dict[str, Any]:
    from scripts import run_showcase

    ref = _unit_image_path(out_dir, stem, "vanilla_vae")
    notes: list[str] = []
    score_fn = None
    if with_lpips:
        try:
            score_fn = run_showcase._build_lpips_score_fn()
        except Exception as exc:  # LPIPS is optional evidence; record why it is missing.
            notes.append(f"scorer unavailable: {type(exc).__name__}: {exc}")

    scores: dict[str, dict[str, Any]] = {}
    for condition in _TAEF2_CONDITIONS:
        cand = _unit_image_path(out_dir, stem, condition)
        entry: dict[str, Any] = {
            "ssim": run_showcase._compute_ssim([ref], [cand])["ssim_median"],
            "lpips": None,
        }
        entry.update(_image_stats(ref, cand))
        if score_fn is not None:
            try:
                entry["lpips"] = run_showcase._compute_lpips([ref], [cand], score_fn=score_fn)[
                    "lpips_median"
                ]
            except Exception as exc:  # one arm failing must not discard the other's score
                notes.append(f"{condition}: {type(exc).__name__}: {exc}")
        scores[condition] = entry
    return {
        "scores": scores,
        "lpips_note": "; ".join(notes) or None,
        "verdict": _verdict(scores),
    }


def _package_version(pkg: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _utc_now() -> datetime:
    return datetime.now(UTC)


_SHOWCASE_RECIPE_KEYS = frozenset({"quantize", "generation_dtype"})


def _porcelain_z_paths(status: str) -> list[str]:
    """Paths in `git status --porcelain -z` output: `XY path` NUL-terminated, unquoted.

    A rename or copy (`R` or `C` in either status column) is followed by one more NUL field, the
    original path; both paths are listed, the new one first.
    """
    fields = status.split("\0")
    paths: list[str] = []
    index = 0
    while index < len(fields):
        entry = fields[index]
        index += 1
        if not entry:
            continue
        paths.append(entry[3:])
        if "R" in entry[:2] or "C" in entry[:2]:
            paths.append(fields[index])
            index += 1
    return paths


def _dirty_digest(files: list[str]) -> str | None:
    """sha256 over the path and content of every uncommitted file; None when one is unreadable.

    `files` are paths as `git status` names them. A path that is gone (a deletion, the old name
    of a rename) counts as missing, not as empty. An untracked folder is one `dir/` entry there,
    so git lists the files in it, without the ignored ones. Only names and content count, so
    staging a change keeps the digest. git's paths start at its top level; in a checkout nested
    inside another repository they name other files than ours, so there is no digest (None).
    """
    import hashlib

    from scripts import run_showcase

    top = run_showcase._git_stdout("rev-parse", "--show-toplevel")
    if top is None or Path(top.removesuffix("\n")).resolve() != run_showcase._REPO_ROOT.resolve():
        return None
    paths: set[str] = set()
    for name in files:
        if not name.endswith("/"):
            paths.add(name)
            continue
        listed = run_showcase._git_stdout(
            "ls-files", "--others", "--exclude-standard", "-z", "--", name
        )
        if listed is None:
            return None
        paths.update(path for path in listed.split("\0") if path)
    digest = hashlib.sha256()
    for path in sorted(paths):
        try:
            content = _sha256(run_showcase._REPO_ROOT / path)
        except (FileNotFoundError, NotADirectoryError):
            content = "missing"
        except OSError:
            return None
        digest.update(f"{path}\0{content}\0".encode())
    return digest.hexdigest()


def _environment() -> dict[str, Any]:
    """The evidence record every result JSON carries.

    MLX, mflux and mlx-taef versions, hardware, the UTC date, the git commit, and the dirty flag
    with its file list and a digest of those files' content (`git_dirty_digest`, None when the tree
    is clean or the content cannot be told, see `_dirty_digest`). Dirty is judged over the source
    paths run_showcase uses (`git_dirty_scope`): the harnesses rewrite tracked files under
    `_artifacts/` while they run. New files count whatever `status.showUntrackedFiles` says.
    Without git the commit and dirty fields are None (unknown), never a clean reading.
    """
    from scripts import run_showcase

    # run_showcase's hardware block also states its own generation recipe (`quantize`,
    # `generation_dtype`); an A/B record's precision is the unit's `reference` alone.
    hardware = {
        key: value
        for key, value in run_showcase._build_hardware_metadata().items()
        if key not in _SHOWCASE_RECIPE_KEYS
    }
    env: dict[str, Any] = {"hardware": hardware}
    env.update({pkg: _package_version(pkg) for pkg in ("mlx", "mflux", "mlx-taef")})
    env["date_utc"] = _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = run_showcase._git_stdout("rev-parse", "HEAD")
    env["git_commit"] = (commit.strip() or None) if commit is not None else None
    status = run_showcase._git_stdout(
        "status",
        "--porcelain",
        "-z",
        "--untracked-files=normal",
        "--",
        *run_showcase._SOURCE_PATHS,
    )
    files = None if status is None else _porcelain_z_paths(status)
    env["git_dirty"] = None if files is None else bool(files)
    env["git_dirty_files"] = files
    env["git_dirty_digest"] = _dirty_digest(files) if files else None
    env["git_dirty_scope"] = list(run_showcase._SOURCE_PATHS)
    return env


def _staging_dir(out_dir: Path, stem: str, latent_sha256: str) -> Path:
    """One folder per latent file, same bytes or not: `_publish` moves everything in it."""
    return out_dir / f".staging-{stem}-{latent_sha256[:12]}"


def _is_published(
    out_dir: Path,
    stem: str,
    latent_sha256: str,
    *,
    current: dict[str, Any],
    reference: _ReferenceRequest | None = None,
) -> bool:
    """True when `out_dir` holds a complete, scored result for this latent, measured fresh.

    Fresh: every unit was measured by the current git commit, uncommitted changes, mflux and MLX,
    and (with `reference`) the reference unit was built at the precision and source this run asks for.
    Every unit has the image it was written with. The report is not compared with the units:
    `_publish` removes the old one before it replaces any file, so a report that is there was
    published with them.
    """
    try:
        report = json.loads((out_dir / f"{stem}.report.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return report.get("latent_sha256") == latent_sha256 and not _pending_units(
        out_dir, stem, latent_sha256=latent_sha256, current=current, reference=reference
    )


def _publish(staging: Path, out_dir: Path, stem: str) -> None:
    """Remove the old report, then move the staged files over: images, unit results, the report.

    `_is_published` needs the report, every unit result and every image. With the old report
    gone first and the new one moved last, whichever step an interrupt lands on, `--out-dir`
    cannot read as complete before it is, also when it held an older result.
    """

    def _order(path: Path) -> int:
        if path.suffix == ".png":
            return 0
        return 2 if path.name.endswith(".report.json") else 1

    (out_dir / f"{stem}.report.json").unlink(missing_ok=True)
    for path in sorted(staging.iterdir(), key=lambda p: (_order(p), p.name)):
        path.replace(out_dir / path.name)
    staging.rmdir()


def _recover_into_staging(
    staging: Path,
    out_dir: Path,
    stem: str,
    latent_sha256: str,
    *,
    current: dict[str, Any],
    reference: _ReferenceRequest | None = None,
) -> dict[str, str]:
    """Copy back what an interrupted publish already moved, so the run resumes without decoding.

    Publishing moves images first, so a staged result without its image may find it in
    `--out-dir`. The published image is copied back only when it has the digest the staged result
    records: another run may have published one under the same name, and one that cannot be read
    has no digest. A staged image that is still there is not replaced by it. A unit that cannot
    be reused as staged is taken from `--out-dir`, result and image together, only when
    `_rerun_reason` finds nothing against it there: same latent, its own image, current source,
    mflux and MLX (and, for the reference, the precision and source `reference` resolves to).
    Returns, for every unit still to run that has a prior result, why: the reason from the
    published result when nothing is staged, else from the staged one. A unit never measured
    is not listed.
    """
    import shutil

    for condition in _pending_units(
        staging, stem, latent_sha256=latent_sha256, current=current, reference=reference
    ):
        staged_result = _unit_result_path(staging, stem, condition)
        staged_image = _unit_image_path(staging, stem, condition)
        published_image = _unit_image_path(out_dir, stem, condition)
        if condition not in _pending_units(
            out_dir, stem, latent_sha256=latent_sha256, current=current, reference=reference
        ):
            shutil.copy2(_unit_result_path(out_dir, stem, condition), staged_result)
            staged_image.unlink(missing_ok=True)  # it may be there and not open for writing
            shutil.copy2(published_image, staged_image)
        elif staged_result.exists() and published_image.exists() and not staged_image.exists():
            try:
                staged = json.loads(staged_result.read_text())
                published_sha256 = _sha256(published_image)
            except (OSError, json.JSONDecodeError):
                continue
            if (
                staged.get("status") == "ok"
                and staged.get("latent_sha256") == latent_sha256
                and staged.get("image_sha256") == published_sha256
            ):
                shutil.copy2(published_image, staged_image)
    reasons: dict[str, str] = {}
    for condition in CONDITIONS:
        staged_reason = _rerun_reason(
            staging,
            stem,
            condition,
            latent_sha256=latent_sha256,
            current=current,
            reference=reference,
        )
        if staged_reason is None:
            continue
        if staged_reason == "no result":
            published_reason = _rerun_reason(
                out_dir,
                stem,
                condition,
                latent_sha256=latent_sha256,
                current=current,
                reference=reference,
            )
            if published_reason in (None, "no result"):
                continue
            staged_reason = published_reason
        reasons[condition] = staged_reason
    return reasons


def _run_orchestrator(args: argparse.Namespace) -> int:
    """Measure each `--latent` in turn, each scored and published on its own.

    A latent stops at its first failed unit, as a single-latent run always did; the next latent
    still runs (every unit is its own subprocess, so nothing carries over), and the exit code is
    nonzero when any latent failed.
    """
    codes = [
        _run_latent(
            latent,
            args.out_dir,
            no_lpips=args.no_lpips,
            reference_quantize=args.reference_quantize,
            flux3_reference=args.flux3_reference,
        )
        for latent in args.latent
    ]
    return 1 if any(codes) else 0


def _run_latent(
    latent: Path,
    out_dir: Path,
    *,
    no_lpips: bool,
    reference_quantize: str | None = None,
    flux3_reference: str | None = None,
) -> int:
    """Run the pending units in a staging directory; publish into `out_dir` only as a whole.

    `out_dir` may already hold another latent's results, or another reference's, under the same
    file names. Units are therefore written to `.staging-<stem>-<sha>` and moved over only after
    every unit succeeded and the report was scored. The old report is removed before the first
    move, so a failed or interrupted run never leaves an old report next to images or unit
    results of another run. A later run resumes from the staged units, reusing only units that
    still have the image they were written with and were measured by the current source, mflux
    and MLX, and a reference unit only when it was built at the precision and source this run
    asks for; the report's `rerun` names every unit this run decoded again and why (a unit
    measured for the first time is not listed).
    When the code changed while the units ran, or a unit's uncommitted source could not be read,
    nothing is published and the exit code is 1.
    """
    stem = latent.stem
    latent_sha256 = _sha256(latent)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{stem}.report.json"
    current = _environment()
    reference = _ReferenceRequest(
        latent=latent, reference_quantize=reference_quantize, flux3_reference=flux3_reference
    )
    if _is_published(out_dir, stem, latent_sha256, current=current, reference=reference):
        report = json.loads(report_path.read_text())
        print(json.dumps({"scores": report["scores"], "verdict": report["verdict"]}, indent=2))
        print(f"[skip] already measured for this latent: {report_path}", flush=True)
        return 0

    staging = _staging_dir(out_dir, stem, latent_sha256)
    staging.mkdir(exist_ok=True)
    rerun = _recover_into_staging(
        staging, out_dir, stem, latent_sha256, current=current, reference=reference
    )
    for condition in _pending_units(
        staging, stem, latent_sha256=latent_sha256, current=current, reference=reference
    ):
        print(f"[run] {condition} ({rerun.get(condition, 'pending')})", flush=True)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            condition,
            "--latent",
            str(latent),
            "--out-dir",
            str(staging),
        ]
        if condition == "vanilla_vae" and reference_quantize is not None:
            cmd += ["--reference-quantize", reference_quantize]
        if condition == "vanilla_vae" and flux3_reference is not None:
            cmd += ["--flux3-reference", flux3_reference]
        try:
            proc = subprocess.run(cmd, timeout=_WORKER_TIMEOUT_S[condition], check=False)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -1
        if code != 0:
            _unit_result_path(staging, stem, condition).write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "condition": condition,
                        "latent_sha256": latent_sha256,
                        "returncode": code,
                        "environment": _environment(),
                    }
                )
            )
            print(f"[stop] {condition} failed (returncode {code}); staged in {staging}", flush=True)
            return 1
        print(f"[end] {condition}", flush=True)

    units = {c: json.loads(_unit_result_path(staging, stem, c).read_text()) for c in CONDITIONS}
    unreadable = _unreadable_source(units)
    if unreadable:
        print(
            f"[stop] the uncommitted source could not be read for {', '.join(unreadable)}, so the "
            f"units may have run different code; nothing published, staged in {staging}. Running "
            "again does not help by itself: commit the change, or remove what git cannot read",
            flush=True,
        )
        return 1
    mixed = _mixed_code(units)
    if mixed is not None:
        print(
            f"[stop] the units were measured by different code, nothing published ({mixed}); "
            f"staged in {staging}, run again to redo the outdated ones",
            flush=True,
        )
        return 1

    report = {
        "latent": latent.name,
        "latent_sha256": latent_sha256,
        "units": units,
        "rerun": rerun,
        **_score(staging, stem, with_lpips=not no_lpips),
        "environment": _environment(),
    }
    (staging / report_path.name).write_text(json.dumps(report, indent=2))
    _publish(staging, out_dir, stem)
    print(json.dumps({"scores": report["scores"], "verdict": report["verdict"]}, indent=2))
    print(f"[report] {report_path}", flush=True)
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latent",
        type=Path,
        action="append",
        required=True,
        help="A captured FLUX.2 Klein or FLUX 3 Image Klein latent; repeat to measure several.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("_artifacts/ab_taef2_bn_domain"))
    parser.add_argument("--no-lpips", action="store_true", help="Score with SSIM only.")
    parser.add_argument(
        "--reference-quantize",
        choices=sorted(_QUANTIZE_LABELS),
        default=None,
        help="Weight precision of the full-VAE reference (it also reaches the VAE's attention "
        "layers). Default: 4 bits for FLUX.2 Klein, the capture's own precision for FLUX 3. "
        "bf16 for FLUX.2 Klein needs only the FLUX.2-klein-4B VAE file, from the local cache.",
    )
    parser.add_argument(
        "--flux3-reference",
        choices=("vae-only", "full-model"),
        default=None,
        help="How the FLUX 3 full-VAE reference is built: vae-only reads the checkpoint's VAE "
        "files alone (bf16 only, from the local cache), full-model builds the whole model. "
        "Default: vae-only for a bf16 reference, full-model for a quantized one. The FLUX.2 "
        "Klein reference ignores it.",
    )
    parser.add_argument("--worker", choices=CONDITIONS, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the orchestrator, or one worker when `--worker` is set."""
    parser = _build_argparser()
    args = parser.parse_args(argv)
    if args.worker:
        if len(args.latent) != 1:
            parser.error("a worker decodes exactly one --latent")
        args.latent = args.latent[0]
        return _worker_main(args)
    missing = [str(latent) for latent in args.latent if not latent.is_file()]
    if missing:
        parser.error(f"--latent file not found: {', '.join(missing)}")
    # Published files are named `<stem>.<condition>.*`, so two latents with one stem would
    # overwrite each other's images and report; macOS file systems ignore case by default.
    stems = [latent.stem.casefold() for latent in args.latent]
    clashes = sorted({stem for stem in stems if stems.count(stem) > 1})
    if clashes:
        parser.error(f"two --latent files share a file stem: {', '.join(clashes)}")
    return _run_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main())
