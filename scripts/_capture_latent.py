"""One-shot helper to capture a FLUX latent for use in the showcase.

Generates one fixed-seed image and saves the final latent (before VAE
decode) to `tests/fixtures/showcase_latents/<variant>.safetensors` plus
a `.sha256` sidecar. Run this once per variant when refreshing the
showcase fixtures.

Wall-clock ETAs (M1 Max, quantize=4):
- flux1-dev: ~1-2 min
- flux2-klein-base-4b: ~7-10 min
- krea-2-turbo: ~25-45 min cold cache / ~5-10 min warm (first run downloads ~36 GB of
  Krea-2-Turbo weights; observed ~25 MB/s puts the download alone at ~25 min)
- flux3-image-klein / flux3-image-klein-base (bf16 by default, `--quantize 8` as the fallback):
  one capture measured, of the distilled flux3-image-klein at 512x512, 16 steps, bf16, warm
  cache, MLX 0.32.2: the 16 denoise steps took about 24 s, and the watchdog read a peak of
  about 19.4 GiB of MLX memory (active + cache) on a 32 GB M1 Max (read from that run's
  output). flux3-image-klein-base has not been run. A cold cache downloads ~21 GB per
  checkpoint (transformer ~11.1 GB, text encoder ~8.9 GB, VAE ~0.3 GB; at the ~25 MB/s seen
  above, ~15 min), and the mflux defaults run 16 steps (distilled, no guidance) or 50 steps
  with guidance 3.5 (Base, two transformer passes per step). The 3600 s wall budget below
  covers download plus run.

Every capture writes its recipe (variant, prompt, seed, steps, guidance, weight precision) into
the safetensors metadata; FLUX.2 Klein and FLUX 3 captures also write `family`, which the A/B
script reads to pick the full-VAE reference.

A watchdog thread aborts the run (writing `<out-dir>/<variant>.abort.json` and exiting
nonzero) if active memory nears the device ceiling or the wall budget is exceeded —
same discipline as `scripts/run_showcase.py`'s `_install_live_watchdog`, sized down for a
single-shot capture instead of a multi-scenario orchestrator.

Usage:
    uv run python scripts/_capture_latent.py --variant flux1-dev
    uv run python scripts/_capture_latent.py --variant flux2-klein-base-4b
    uv run python scripts/_capture_latent.py --variant krea-2-turbo
    uv run python scripts/_capture_latent.py --variant flux3-image-klein --out-dir _artifacts/flux3
    uv run python scripts/_capture_latent.py --variant flux3-image-klein-base --quantize 8 \
        --out-dir _artifacts/flux3
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx

_SUPPORTED_VARIANTS = [
    "flux1-dev",
    "flux2-klein-base-4b",
    "z-image-turbo",
    "krea-2-turbo",
    "flux3-image-klein",
    "flux3-image-klein-base",
]
# The latent family a variant's file declares in its safetensors metadata. The A/B script's
# full-VAE reference reads it to pick the model it decodes with; a file without one is read as
# FLUX.2 Klein (the committed showcase fixture predates the field).
_FAMILY = {
    "flux2-klein-base-4b": "flux2-klein",
    "flux3-image-klein": "flux3-image-klein",
    "flux3-image-klein-base": "flux3-image-klein-base",
}
# Weight precision per variant: the older captures all ran at 4 bits. FLUX 3 runs in bf16 (its
# checkpoints ship bf16; 8 bits is the fallback when bf16 does not fit) and is the only family
# whose recipe is chosen per run, so it defaults to None (no quantization).
_DEFAULT_QUANTIZE: dict[str, int | None] = {
    "flux1-dev": 4,
    "flux2-klein-base-4b": 4,
    "z-image-turbo": 4,
    "krea-2-turbo": 4,
    "flux3-image-klein": None,
    "flux3-image-klein-base": None,
}
_QUANTIZE_CHOICES = {"bf16": None, "8": 8, "4": 4}
_DEFAULT_OUT_DIR = Path(__file__).parent.parent / "tests" / "fixtures" / "showcase_latents"

# Wall budget is a backstop, not an ETA estimate: a cold-cache krea-2-turbo run downloads
# ~36 GB at an observed ~25 MB/s (~25 min) before generation even starts, plus model load +
# an 8-step generation. 3600s (60 min) leaves real margin above that ~25-45 min cold-cache
# range (a prior 1200s budget aborted a real run mid-download with memory nowhere near the
# ceiling — see krea_2_turbo.abort.json, active_memory_bytes: 128). Memory headroom mirrors
# run_showcase.py's _MEMORY_HEADROOM_BYTES (abort at memory_size - 4 GiB).
_WALL_BUDGET_S = 3600.0
_MEMORY_HEADROOM_BYTES = 4 * 1024**3
# Same accounting as run_showcase.py's live workers: the watchdog counts MLX's retained cache
# toward the ceiling and states the bound it installed; the memory limit already drains the
# pool under pressure, so the bound matters in the low-active phases and for the record. It
# tracks run_showcase._LIVE_CACHE_LIMIT_BYTES (captures run the same generation recipes).
_CAPTURE_CACHE_LIMIT_BYTES = 4 * 1024**3
_WATCHDOG_INTERVAL_S = 0.05
# A bf16 FLUX 3 capture is planned at 20-21 GiB (wired 20 GiB, memory limit 22 GiB); the
# generic memory_size - 4 GiB ceiling (28 GiB on a 32 GiB Mac) sits in the paging zone, so
# FLUX 3 aborts at 24 GiB active+cache instead. It caps the generic ceiling, never raises it.
_FLUX3_CAPTURE_CEILING_BYTES = 24 * 1024**3
_VARIANT_CEILING_BYTES: dict[str, int] = {
    "flux3-image-klein": _FLUX3_CAPTURE_CEILING_BYTES,
    "flux3-image-klein-base": _FLUX3_CAPTURE_CEILING_BYTES,
}


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        required=True,
        choices=_SUPPORTED_VARIANTS,
        help="Flux variant to capture a latent from.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_DEFAULT_OUT_DIR,
        help="Directory to write the safetensors + sidecar into.",
    )
    parser.add_argument(
        "--prompt",
        default="a red apple on a wooden table",
        help="Fixed prompt for reproducibility.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Override inference steps. Defaults: flux1-dev=14, flux2-klein-base-4b=4.",
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=None,
        help=(
            "Override CFG guidance. Defaults: flux1-dev=3.5, flux2-klein-base-4b=1.0. "
            "Refused for flux3-image-klein and z-image-turbo, which run without guidance."
        ),
    )
    parser.add_argument(
        "--quantize",
        choices=sorted(_QUANTIZE_CHOICES),
        default=None,
        help="Weight precision. Defaults: 4 bits, except FLUX 3 Image Klein (bf16).",
    )
    return parser


_DEFAULT_STEPS = {
    "flux1-dev": 14,
    "flux2-klein-base-4b": 4,
    "z-image-turbo": 4,
    "krea-2-turbo": 8,
    # mflux 0.24.0 flux3_klein_core.py:149-155 (`_resolve_sampling`): 16 steps for the distilled
    # checkpoint, 50 for Base.
    "flux3-image-klein": 16,
    "flux3-image-klein-base": 50,
}
_DEFAULT_GUIDANCE: dict[str, float | None] = {
    "flux1-dev": 3.5,
    "flux2-klein-base-4b": 1.0,
    # Z-Image-Turbo is distilled (supports_guidance=False); mflux force-overrides guidance to
    # 0.0 internally (mflux 0.24.0 z_image.py:70-72), so 0.0 is the effective value regardless
    # of what is passed. Naming any other value would make the recipe lie about the run mflux
    # performed, so an override is refused (_NO_GUIDANCE_VARIANTS).
    "z-image-turbo": 0.0,
    # Krea-2-Turbo's own CLI (mflux/models/krea2/cli/krea2_generate.py) defaults to
    # DEFAULT_STEPS=8 / DEFAULT_GUIDANCE=1.0 (er_sde scheduler) — mirrored here verbatim.
    "krea-2-turbo": 1.0,
    # mflux 0.24.0 flux3_klein_core.py:153-155: the distilled checkpoint has no guidance
    # (supports_guidance=False, mflux passes None whatever it is given); Base defaults to
    # GUIDANCE_SCALE = 3.5 (cli/defaults/defaults.py:15).
    "flux3-image-klein": None,
    "flux3-image-klein-base": 3.5,
}
# Checkpoints that ignore any guidance value; an override for them is refused.
_NO_GUIDANCE_VARIANTS = frozenset({"flux3-image-klein", "z-image-turbo"})


def _abort_artifact_path(variant: str, out_dir: Path) -> Path:
    """Where a capture-watchdog abort artifact for `variant` lives, if one exists."""
    return out_dir / f"{variant.replace('-', '_')}.abort.json"


def _watchdog_breach_reason(
    *,
    active_bytes: int,
    cache_bytes: int,
    ceiling_bytes: int,
    elapsed_s: float,
    wall_budget_s: float,
) -> str | None:
    """Return the first capture-run safety limit that has been breached.

    Memory is the MLX allocator's resident footprint, active plus retained cache, as in
    scripts/run_showcase.py's `_live_watchdog_breach_reason`; non-MLX process memory is
    covered only by the 4 GiB headroom under the ceiling.
    """
    if active_bytes + cache_bytes >= ceiling_bytes:
        return "memory_ceiling"
    if elapsed_s > wall_budget_s:
        return "wall_budget"
    return None


class _CaptureWatchdog:
    """Cooperatively stop a capture-run watchdog thread once generation finishes.

    `policy` states the limits the thread enforced (ceiling, cache bound, polling cadence,
    wall budget); `observed` holds the high-water marks it saw (active plus cache, and the
    cache term alone) plus the sample count.
    """

    def __init__(
        self,
        stop_event: threading.Event,
        thread: threading.Thread,
        policy: dict[str, object],
        observed: dict[str, object],
    ) -> None:
        self._stop_event = stop_event
        self._thread = thread
        self.policy = policy
        self.observed = observed

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)


def _commit_capture_watchdog_abort(
    abort_path: Path, payload: dict[str, object], *, stop_event: threading.Event
) -> None:
    """Durably record a capture-watchdog abort, then kill the process with exit code 70.

    Mirrors scripts/run_showcase.py's `_commit_watchdog_abort`: skips entirely when
    generation already signalled completion (`stop_event` set), so a breach observed in
    the same instant can't overwrite a real result. The exit still fires even if the
    abort record can't be written — dying without an artifact beats surviving past the
    safety ceiling (a daemon thread that dies mid-write with no `finally` would silently
    drop the memory backstop).
    """
    if stop_event.is_set():
        return
    try:
        abort_path.write_text(json.dumps(payload, indent=2))
    finally:
        os._exit(70)


def _install_capture_watchdog(
    variant: str,
    out_dir: Path,
    *,
    interval_s: float = _WATCHDOG_INTERVAL_S,
    wall_budget_s: float = _WALL_BUDGET_S,
    cache_limit_bytes: int = _CAPTURE_CACHE_LIMIT_BYTES,
) -> _CaptureWatchdog:
    """Abort a heavy capture run before it exhausts unified memory or its wall budget.

    Modeled on scripts/run_showcase.py's `_install_live_watchdog`: bounds MLX's retained
    cache at `cache_limit_bytes`, then a daemon thread polls active plus cached allocator
    bytes and elapsed wall time every `interval_s`, and on breach writes an honest abort
    artifact (`<out-dir>/<variant>.abort.json`) before killing the process with a nonzero
    exit — no partial/misleading latent fixture is ever written. A sample that raises aborts
    too (reason `sample_error`) instead of leaving the run with a dead backstop.
    """
    memory_size = int(mx.device_info().get("memory_size", 0))
    if memory_size <= _MEMORY_HEADROOM_BYTES:
        raise RuntimeError(f"could not establish a safe memory ceiling from {memory_size} bytes")
    ceiling_bytes = memory_size - _MEMORY_HEADROOM_BYTES
    variant_ceiling = _VARIANT_CEILING_BYTES.get(variant)
    if variant_ceiling is not None:
        ceiling_bytes = min(ceiling_bytes, variant_ceiling)
    mx.set_cache_limit(cache_limit_bytes)
    policy: dict[str, object] = {
        "ceiling_bytes": ceiling_bytes,
        "cache_limit_bytes": cache_limit_bytes,
        "interval_s": interval_s,
        "wall_budget_s": wall_budget_s,
    }
    print(
        f"watchdog[{variant}]: ceiling {ceiling_bytes / 1024**3:.1f} GiB on active+cache, "
        f"cache bound {cache_limit_bytes / 1024**3:.1f} GiB, poll {interval_s} s, "
        f"wall {wall_budget_s:.0f} s"
    )
    observed: dict[str, object] = {
        "peak_total_memory_bytes": 0,
        "peak_cache_memory_bytes": 0,
        "samples": 0,
    }
    stop_event = threading.Event()
    started = time.monotonic()
    abort_path = _abort_artifact_path(variant, out_dir)

    def _watch() -> None:
        while not stop_event.wait(interval_s):
            elapsed_s = time.monotonic() - started
            try:
                active_bytes = int(mx.get_active_memory())
                cache_bytes = int(mx.get_cache_memory())
            except Exception as exc:
                _commit_capture_watchdog_abort(
                    abort_path,
                    {
                        "status": "aborted",
                        "variant": variant,
                        "reason": "sample_error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "elapsed_s": elapsed_s,
                        **policy,
                    },
                    stop_event=stop_event,
                )
                continue
            observed["samples"] = int(observed["samples"]) + 1  # type: ignore[call-overload]
            observed["peak_total_memory_bytes"] = max(
                int(observed["peak_total_memory_bytes"]),  # type: ignore[call-overload]
                active_bytes + cache_bytes,
            )
            observed["peak_cache_memory_bytes"] = max(
                int(observed["peak_cache_memory_bytes"]),  # type: ignore[call-overload]
                cache_bytes,
            )
            reason = _watchdog_breach_reason(
                active_bytes=active_bytes,
                cache_bytes=cache_bytes,
                ceiling_bytes=ceiling_bytes,
                elapsed_s=elapsed_s,
                wall_budget_s=wall_budget_s,
            )
            if reason is None:
                continue
            _commit_capture_watchdog_abort(
                abort_path,
                {
                    "status": "aborted",
                    "variant": variant,
                    "reason": reason,
                    "active_memory_bytes": active_bytes,
                    "cache_memory_bytes": cache_bytes,
                    "total_memory_bytes": active_bytes + cache_bytes,
                    "elapsed_s": elapsed_s,
                    **policy,
                },
                stop_event=stop_event,
            )

    thread = threading.Thread(target=_watch, name=f"{variant}-capture-watchdog", daemon=True)
    thread.start()
    return _CaptureWatchdog(stop_event, thread, policy, observed)


def _install_memory_caps() -> None:
    """Pin hardware-aware wired + soft memory caps. Idempotent.

    Delegates to mlx_taef._memory_caps.install_memory_caps which clamps
    the desired (20 GB / 22 GB) targets to whatever fits the actual
    device — preserves user-machine behavior, doesn't crash CI runners.
    """
    from mlx_taef._memory_caps import install_memory_caps

    install_memory_caps()


def _write_sha256_sidecar(target: Path) -> Path:
    """Write a `<target>.sha256` file next to `target`.

    The content is the SHA-256 of target's bytes plus the basename, in the
    standard `<hex>  <filename>` format that `shasum -c` understands.
    """
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    sidecar = target.with_suffix(target.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {target.name}\n")
    return sidecar


class _LatentCaptureCallback:
    """AfterLoopCallback that stores the final latent on self for retrieval.

    mflux's CallbackRegistry duck-types: any object with `call_after_loop` is
    registered as an AfterLoopCallback. No base class needed.
    """

    def __init__(self) -> None:
        self.latents: mx.array | None = None

    def call_after_loop(
        self,
        *,
        seed: int,
        prompt: str,
        latents: mx.array,
        config: object,
    ) -> None:
        # Force evaluation so the captured array isn't a lazy graph reference.
        mx.eval(latents)
        self.latents = latents


def _capture_flux1_latent(
    flux: object,
    *,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int,
    guidance: float,
) -> mx.array:
    """Run flux1 generation and intercept the final packed latent via callback."""
    capture = _LatentCaptureCallback()
    flux.callbacks.register(capture)  # type: ignore[attr-defined]
    flux.generate_image(  # type: ignore[attr-defined]
        seed=seed,
        prompt=prompt,
        num_inference_steps=num_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    if capture.latents is None:
        raise RuntimeError("AfterLoopCallback did not fire — mflux contract changed?")
    return capture.latents


def _capture_flux2_latent(
    flux: object,
    *,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int,
    guidance: float,
) -> mx.array:
    """FLUX.2 equivalent of _capture_flux1_latent."""
    capture = _LatentCaptureCallback()
    flux.callbacks.register(capture)  # type: ignore[attr-defined]
    flux.generate_image(  # type: ignore[attr-defined]
        seed=seed,
        prompt=prompt,
        num_inference_steps=num_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    if capture.latents is None:
        raise RuntimeError("AfterLoopCallback did not fire — mflux contract changed?")
    return capture.latents


def _capture_zimage_latent(
    flux: object,
    *,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int,
    guidance: float,
) -> mx.array:
    """Z-Image equivalent of _capture_flux1_latent.

    mflux's Z-Image in-loop latent is (16, 1, h, w).  The AfterLoopCallback
    receives the same packed shape, which is what the SSIM gate and showcase
    downstream expect.
    """
    capture = _LatentCaptureCallback()
    flux.callbacks.register(capture)  # type: ignore[attr-defined]
    flux.generate_image(  # type: ignore[attr-defined]
        seed=seed,
        prompt=prompt,
        num_inference_steps=num_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    if capture.latents is None:
        raise RuntimeError("AfterLoopCallback did not fire — mflux contract changed?")
    return capture.latents


def _capture_krea2_latent(
    flux: object,
    *,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int,
    guidance: float,
) -> mx.array:
    """Krea 2 equivalent of _capture_flux1_latent.

    mflux's Krea 2 in-loop latent is (1, 16, h//8, w//8) NCHW — Krea2LatentCreator's
    create_noise/pack_latents/unpack_latents are all identity, so the AfterLoopCallback
    receives the same raw shape the denoise loop produces (see kernels/krea2.py docstring).
    """
    capture = _LatentCaptureCallback()
    flux.callbacks.register(capture)  # type: ignore[attr-defined]
    flux.generate_image(  # type: ignore[attr-defined]
        seed=seed,
        prompt=prompt,
        num_inference_steps=num_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    if capture.latents is None:
        raise RuntimeError("AfterLoopCallback did not fire — mflux contract changed?")
    return capture.latents


def _capture_flux3_latent(
    flux: object,
    *,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int,
    guidance: float | None,
) -> mx.array:
    """FLUX 3 Image Klein equivalent of _capture_flux1_latent.

    mflux's FLUX 3 in-loop latent is the packed, BN-normalized `(1, (H/16)*(W/16), 128)` token
    tensor (flux3_latent_creator.py:22-26), the same layout as FLUX.2 Klein's; `guidance` is
    None for the distilled checkpoint, which has none.
    """
    capture = _LatentCaptureCallback()
    flux.callbacks.register(capture)  # type: ignore[attr-defined]
    flux.generate_image(  # type: ignore[attr-defined]
        seed=seed,
        prompt=prompt,
        num_inference_steps=num_steps,
        height=height,
        width=width,
        guidance=guidance,
    )
    if capture.latents is None:
        raise RuntimeError("AfterLoopCallback did not fire — mflux contract changed?")
    return capture.latents


def _resolve_recipe(
    variant: str, num_steps: int | None, guidance: float | None, quantize: str | None
) -> tuple[int, float | None, int | None]:
    """Steps, guidance and weight bits a capture runs with: the override, else the default.

    Raises ValueError for a guidance override on a checkpoint without guidance (distilled
    FLUX 3: mflux passes None whatever it is given, flux3_klein_core.py:149-155; Z-Image-Turbo:
    mflux forces 0.0, z_image.py:70-72), so the recipe never names a value the run did not use.
    """
    if guidance is not None and variant in _NO_GUIDANCE_VARIANTS:
        raise ValueError(f"{variant} runs without guidance; drop --guidance")
    steps = num_steps if num_steps is not None else _DEFAULT_STEPS[variant]
    cfg = guidance if guidance is not None else _DEFAULT_GUIDANCE[variant]
    bits = _QUANTIZE_CHOICES[quantize] if quantize is not None else _DEFAULT_QUANTIZE[variant]
    return steps, cfg, bits


def _capture(
    variant: str,
    prompt: str,
    seed: int,
    height: int,
    width: int,
    num_steps: int | None,
    guidance: float | None,
    quantize: str | None = None,
) -> dict[str, mx.array]:
    """Run generation and return arrays to be saved (latent + optional BN stats)."""
    steps, cfg, bits = _resolve_recipe(variant, num_steps, guidance, quantize)

    if variant in ("flux3-image-klein", "flux3-image-klein-base"):
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein

        model_config = (
            ModelConfig.flux3_image_klein_base()
            if variant == "flux3-image-klein-base"
            else ModelConfig.flux3_image_klein()
        )
        flux = Flux3Klein(quantize=bits, model_config=model_config)
        latent = _capture_flux3_latent(
            flux,
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_steps=steps,
            guidance=cfg,
        )
        expected = (1, (height // 16) * (width // 16), 128)
        if tuple(latent.shape) != expected:
            raise RuntimeError(
                f"FLUX 3 latent has shape {tuple(latent.shape)}, expected {expected}"
            )
        latent = latent.astype(mx.float32)
        bn_mean = mx.array(flux.vae.bn.running_mean)
        bn_var = mx.array(flux.vae.bn.running_var)
        mx.eval(latent, bn_mean, bn_var)
        return {
            "latent": latent,
            "bn_mean": bn_mean,
            "bn_var": bn_var,
            "height": mx.array([height], dtype=mx.int32),
            "width": mx.array([width], dtype=mx.int32),
        }

    if cfg is None:  # pragma: no cover - only FLUX 3 distilled has no guidance
        raise ValueError(f"{variant} needs a guidance value")

    if variant == "flux1-dev":
        from mflux.models.flux.variants.txt2img.flux import Flux1

        flux = Flux1.from_name("dev", quantize=4)
        latent = _capture_flux1_latent(
            flux,
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_steps=steps,
            guidance=cfg,
        )
        return {
            "latent": latent,
            "height": mx.array([height], dtype=mx.int32),
            "width": mx.array([width], dtype=mx.int32),
        }

    if variant == "flux2-klein-base-4b":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein

        flux = Flux2Klein(quantize=4, model_config=ModelConfig.flux2_klein_base_4b())
        latent = _capture_flux2_latent(
            flux,
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_steps=steps,
            guidance=cfg,
        )
        # Also persist the VAE BN stats so downstream TAEF2 decoders don't
        # need to re-load Flux2Klein just to read them. See unpack_flux2_latent.
        bn_mean = mx.array(flux.vae.bn.running_mean)  # type: ignore[attr-defined]
        bn_var = mx.array(flux.vae.bn.running_var)  # type: ignore[attr-defined]
        mx.eval(bn_mean, bn_var)
        return {
            "latent": latent,
            "bn_mean": bn_mean,
            "bn_var": bn_var,
            "height": mx.array([height], dtype=mx.int32),
            "width": mx.array([width], dtype=mx.int32),
        }

    if variant == "z-image-turbo":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.z_image.variants.z_image import ZImage as MfluxZImage

        flux = MfluxZImage(quantize=4, model_config=ModelConfig.z_image_turbo())
        latent = _capture_zimage_latent(
            flux,
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_steps=steps,
            guidance=cfg,
        )
        assert latent.shape == (16, 1, height // 8, width // 8), latent.shape
        return {
            "latent": latent,
            "height": mx.array([height], dtype=mx.int32),
            "width": mx.array([width], dtype=mx.int32),
        }

    if variant == "krea-2-turbo":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.krea2.variants.txt2img.krea2 import Krea2

        flux = Krea2(quantize=4, model_config=ModelConfig.krea2())
        latent = _capture_krea2_latent(
            flux,
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_steps=steps,
            guidance=cfg,
        )
        assert latent.shape == (1, 16, height // 8, width // 8), latent.shape
        return {
            "latent": latent,
            "height": mx.array([height], dtype=mx.int32),
            "width": mx.array([width], dtype=mx.int32),
        }

    raise ValueError(f"unsupported variant: {variant}")  # pragma: no cover


def main(argv: list[str] | None = None) -> int:
    parser = _build_argparser()
    args = parser.parse_args(argv)
    if args.quantize is not None and _DEFAULT_QUANTIZE[args.variant] is not None:
        parser.error(
            f"--quantize applies to FLUX 3 Image Klein only; {args.variant} runs at 4 bits"
        )
    try:
        steps, cfg, bits = _resolve_recipe(
            args.variant, args.num_steps, args.guidance, args.quantize
        )
    except ValueError as exc:
        parser.error(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Drop any stale abort artifact from a prior aborted run before installing the watchdog,
    # so a later successful capture never leaves a misleading abort record lingering next to it.
    _abort_artifact_path(args.variant, args.out_dir).unlink(missing_ok=True)
    _install_memory_caps()

    watchdog = _install_capture_watchdog(args.variant, args.out_dir)
    try:
        arrays = _capture(
            variant=args.variant,
            prompt=args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_steps=args.num_steps,
            guidance=args.guidance,
            quantize=args.quantize,
        )
    finally:
        watchdog.stop()
    print(f"watchdog[{args.variant}]: observed {json.dumps(watchdog.observed)}")

    # Filename uses underscore separator (filesystem-safe) regardless of variant naming.
    safe_name = args.variant.replace("-", "_")
    target = args.out_dir / f"{safe_name}.safetensors"

    metadata = {
        "variant": args.variant,
        "prompt": args.prompt,
        "seed": str(args.seed),
        "num_steps": str(steps),
        "guidance": "none" if cfg is None else str(cfg),
        "quantize": "bf16" if bits is None else str(bits),
        "watchdog_ceiling_bytes": str(watchdog.policy["ceiling_bytes"]),
    }
    if args.variant in _FAMILY:
        metadata["family"] = _FAMILY[args.variant]
    mx.save_safetensors(str(target), arrays, metadata=metadata)
    sidecar = _write_sha256_sidecar(target)

    print(f"Wrote {target} ({target.stat().st_size} bytes)")
    print(f"Wrote {sidecar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
