"""Plumbing tests for scripts/_capture_latent.py (mflux.generate_image mocked).

Heavy MLX paths are mocked at the network boundary. Output-path logic and
sha256-sidecar generation run for real against tmp_path.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import pytest


def test_argparse_accepts_known_variants() -> None:
    from scripts._capture_latent import _build_argparser

    parser = _build_argparser()
    args = parser.parse_args(["--variant", "flux1-dev", "--out-dir", "/tmp"])
    assert args.variant == "flux1-dev"
    assert args.out_dir == Path("/tmp")


def test_argparse_rejects_unknown_variant() -> None:
    from scripts._capture_latent import _build_argparser

    parser = _build_argparser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--variant", "nonexistent", "--out-dir", "/tmp"])


def test_sha256_sidecar_is_correct(tmp_path: Path) -> None:
    from scripts._capture_latent import _write_sha256_sidecar

    target = tmp_path / "fake_latent.safetensors"
    target.write_bytes(b"hello world")
    sidecar = _write_sha256_sidecar(target)

    assert sidecar == target.with_suffix(target.suffix + ".sha256")
    content = sidecar.read_text().strip()
    expected_hash = hashlib.sha256(b"hello world").hexdigest()
    assert content.startswith(expected_hash)


def test_main_writes_safetensors_and_sidecar_flux1(tmp_path: Path) -> None:
    """Heavy mflux path mocked; verify the orchestrator writes both files."""
    import mlx.core as mx
    from scripts import _capture_latent

    fake_latent = mx.zeros((1, 16, 32, 32))

    def _fake_capture(**kwargs: object) -> dict[str, mx.array]:
        return {
            "latent": fake_latent,
            "height": mx.array([kwargs["height"]], dtype=mx.int32),  # type: ignore[arg-type]
            "width": mx.array([kwargs["width"]], dtype=mx.int32),  # type: ignore[arg-type]
        }

    with (
        patch.object(_capture_latent, "_capture", side_effect=_fake_capture),
        patch.object(_capture_latent, "_install_memory_caps"),
    ):
        exit_code = _capture_latent.main(
            [
                "--variant",
                "flux1-dev",
                "--out-dir",
                str(tmp_path),
            ]
        )

    assert exit_code == 0
    latent_path = tmp_path / "flux1_dev.safetensors"
    sha_path = tmp_path / "flux1_dev.safetensors.sha256"
    assert latent_path.exists()
    assert sha_path.exists()
    # flux1-dev path stores latent + height + width but NOT bn_mean/bn_var.
    saved = mx.load(str(latent_path))
    assert set(saved.keys()) == {"latent", "height", "width"}


def test_main_persists_bn_stats_for_flux2(tmp_path: Path) -> None:
    """flux2-klein-base-4b path also writes bn_mean + bn_var so downstream
    TAEF2 decoders can reproduce the color-correct output without
    re-loading Flux2Klein."""
    import mlx.core as mx
    from scripts import _capture_latent

    fake_latent = mx.zeros((1, 1024, 128))
    fake_bn_mean = mx.zeros((128,))
    fake_bn_var = mx.ones((128,))

    def _fake_capture(**kwargs: object) -> dict[str, mx.array]:
        return {
            "latent": fake_latent,
            "bn_mean": fake_bn_mean,
            "bn_var": fake_bn_var,
            "height": mx.array([kwargs["height"]], dtype=mx.int32),  # type: ignore[arg-type]
            "width": mx.array([kwargs["width"]], dtype=mx.int32),  # type: ignore[arg-type]
        }

    with (
        patch.object(_capture_latent, "_capture", side_effect=_fake_capture),
        patch.object(_capture_latent, "_install_memory_caps"),
    ):
        exit_code = _capture_latent.main(
            [
                "--variant",
                "flux2-klein-base-4b",
                "--out-dir",
                str(tmp_path),
            ]
        )
    assert exit_code == 0
    latent_path = tmp_path / "flux2_klein_base_4b.safetensors"
    assert latent_path.exists()
    saved = mx.load(str(latent_path))
    assert {"latent", "bn_mean", "bn_var", "height", "width"} <= set(saved.keys())
    assert saved["bn_mean"].shape == (128,)
    assert saved["bn_var"].shape == (128,)


def test_capture_flux1_latent_register_generate_retrieve() -> None:
    """Drives the real register→generate→retrieve contract against the REAL mflux
    CallbackRegistry (no model): register() duck-types call_after_loop into after_loop,
    generate dispatches via after_loop_callbacks(), and the captured, eval'd array is returned.
    Using the real registry means an mflux registration/dispatch change reddens this test."""
    import mlx.core as mx
    from mflux.callbacks.callback_registry import CallbackRegistry
    from scripts._capture_latent import _capture_flux1_latent

    class _FiringFlux:
        def __init__(self, latent: mx.array) -> None:
            self._latent = latent
            self.callbacks = CallbackRegistry()

        def generate_image(
            self, *, seed, prompt, num_inference_steps, height, width, guidance
        ) -> None:
            for cb in self.callbacks.after_loop_callbacks():
                cb.call_after_loop(seed=seed, prompt=prompt, latents=self._latent, config=None)

    latent = mx.arange(4, dtype=mx.float32)
    out = _capture_flux1_latent(
        _FiringFlux(latent), prompt="p", seed=0, height=64, width=64, num_steps=1, guidance=1.0
    )
    assert out.shape == (4,)
    assert bool(mx.all(out == latent))


def test_capture_flux1_latent_raises_when_callback_never_fires() -> None:
    """A generation that never dispatches to the callback must raise the package RuntimeError,
    not silently return None. Real CallbackRegistry; generate_image simply never dispatches."""
    from mflux.callbacks.callback_registry import CallbackRegistry
    from scripts._capture_latent import _capture_flux1_latent

    class _SilentFlux:
        def __init__(self) -> None:
            self.callbacks = CallbackRegistry()

        def generate_image(self, **kwargs: object) -> None:
            pass  # never dispatches to after-loop subscribers

    with pytest.raises(RuntimeError, match="did not fire"):
        _capture_flux1_latent(
            _SilentFlux(), prompt="p", seed=0, height=64, width=64, num_steps=1, guidance=1.0
        )


def test_capture_watchdog_abort_skipped_when_generation_already_stopped(
    monkeypatch, tmp_path: Path
) -> None:
    """A breach observed after stop() must not overwrite the capture's real result."""
    import threading

    import scripts._capture_latent as cl

    writes: list[object] = []
    exits: list[int] = []
    monkeypatch.setattr(
        cl.Path, "write_text", lambda self, text: writes.append(text), raising=False
    )
    monkeypatch.setattr(cl.os, "_exit", lambda code: exits.append(code))

    stop_event = threading.Event()
    stop_event.set()
    cl._commit_capture_watchdog_abort(
        tmp_path / "r.abort.json", {"status": "aborted"}, stop_event=stop_event
    )

    assert writes == []
    assert exits == []


def test_capture_watchdog_abort_writes_then_exits_70(monkeypatch, tmp_path: Path) -> None:
    import threading

    import scripts._capture_latent as cl

    events: list[object] = []
    monkeypatch.setattr(
        cl.Path,
        "write_text",
        lambda self, text: events.append(("write", text)),
        raising=False,
    )
    monkeypatch.setattr(cl.os, "_exit", lambda code: events.append(("exit", code)))

    payload = {"status": "aborted", "reason": "memory_ceiling"}
    cl._commit_capture_watchdog_abort(
        tmp_path / "r.abort.json", payload, stop_event=threading.Event()
    )

    assert events[0][0] == "write"
    assert events[1] == ("exit", 70)


def test_capture_watchdog_abort_exits_even_when_write_fails(monkeypatch, tmp_path: Path) -> None:
    """The capture process must still die (honestly, via exit 70) if the abort record
    can't be written — a dead daemon thread with the memory backstop silently gone would
    be worse than a process that exits without an artifact."""
    import threading

    import scripts._capture_latent as cl

    exits: list[int] = []

    def _broken_write(self: object, text: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cl.Path, "write_text", _broken_write, raising=False)
    monkeypatch.setattr(cl.os, "_exit", lambda code: exits.append(code))

    with pytest.raises(OSError, match="disk full"):
        cl._commit_capture_watchdog_abort(
            tmp_path / "r.abort.json", {"status": "aborted"}, stop_event=threading.Event()
        )
    assert exits == [70]


def test_capture_watchdog_breach_reason_counts_retained_cache_toward_the_ceiling() -> None:
    """Catches: the capture ceiling compared against active memory alone (see the same
    test for scripts/run_showcase.py; the two watchdogs must agree on the accounting)."""
    import scripts._capture_latent as cl

    assert (
        cl._watchdog_breach_reason(
            active_bytes=20, cache_bytes=8, ceiling_bytes=28, elapsed_s=0, wall_budget_s=5
        )
        == "memory_ceiling"
    )
    assert (
        cl._watchdog_breach_reason(
            active_bytes=20, cache_bytes=7, ceiling_bytes=28, elapsed_s=0, wall_budget_s=5
        )
        is None
    )
    assert (
        cl._watchdog_breach_reason(
            active_bytes=20, cache_bytes=7, ceiling_bytes=28, elapsed_s=6, wall_budget_s=5
        )
        == "wall_budget"
    )


def _install_capture_watchdog_with_fake_mlx(
    monkeypatch,
    tmp_path: Path,
    *,
    active_bytes: object,
    cache_bytes: int,
    variant: str = "flux1-dev",
) -> tuple[object, list[dict[str, object]]]:
    """Run the real capture watchdog thread against a fake MLX memory API (32 GiB device).

    `active_bytes` may be an exception instance, raised by the active-memory sample. The
    abort commit is replaced by a recorder that stops the thread, so exactly one payload is
    observed and the process is never exited.
    """
    import threading

    import scripts._capture_latent as cl

    monkeypatch.setattr(cl.mx, "device_info", lambda: {"memory_size": 32 * 1024**3})
    monkeypatch.setattr(cl.mx, "set_cache_limit", lambda n: 0)

    def _active() -> int:
        if isinstance(active_bytes, BaseException):
            raise active_bytes
        return int(active_bytes)  # type: ignore[call-overload]

    monkeypatch.setattr(cl.mx, "get_active_memory", _active)
    monkeypatch.setattr(cl.mx, "get_cache_memory", lambda: cache_bytes)

    payloads: list[dict[str, object]] = []

    def _record_abort(
        abort_path: Path, payload: dict[str, object], *, stop_event: threading.Event
    ) -> None:
        payloads.append(payload)
        stop_event.set()

    monkeypatch.setattr(cl, "_commit_capture_watchdog_abort", _record_abort)
    watchdog = cl._install_capture_watchdog(variant, tmp_path, interval_s=0.005)
    watchdog._thread.join(timeout=5)
    alive = watchdog._thread.is_alive()
    watchdog.stop()  # a thread that never aborted must not leak into the next test's recorder
    assert not alive, "watchdog thread never reached the abort path"
    return watchdog, payloads


def test_capture_watchdog_aborts_on_active_plus_cache_and_records_both(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: `_watch` sampling `mx.get_active_memory()` only — 20 GiB active under a
    28 GiB ceiling, but 29 GiB with the retained cache counted."""
    active = 20 * 1024**3
    cache = 9 * 1024**3
    _, payloads = _install_capture_watchdog_with_fake_mlx(
        monkeypatch, tmp_path, active_bytes=active, cache_bytes=cache
    )

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["reason"] == "memory_ceiling"
    assert payload["variant"] == "flux1-dev"
    assert payload["active_memory_bytes"] == active
    assert payload["cache_memory_bytes"] == cache
    assert payload["total_memory_bytes"] == active + cache
    assert payload["ceiling_bytes"] == 28 * 1024**3


@pytest.mark.parametrize("variant", ["flux3-image-klein", "flux3-image-klein-base"])
def test_flux3_capture_watchdog_aborts_at_24_gib_on_a_32_gib_machine(
    monkeypatch, tmp_path: Path, variant: str
) -> None:
    """Catches: a bf16 FLUX 3 capture allowed to climb to the generic 28 GiB ceiling (the
    paging zone on this machine); 20 GiB active + 4.5 GiB cache must already abort."""
    active = 20 * 1024**3
    cache = 4 * 1024**3 + 512 * 1024**2
    _, payloads = _install_capture_watchdog_with_fake_mlx(
        monkeypatch, tmp_path, active_bytes=active, cache_bytes=cache, variant=variant
    )

    assert len(payloads) == 1
    assert payloads[0]["reason"] == "memory_ceiling"
    assert payloads[0]["variant"] == variant
    assert payloads[0]["ceiling_bytes"] == 24 * 1024**3


@pytest.mark.parametrize(
    ("variant", "memory_gib", "ceiling_gib"),
    [
        ("flux3-image-klein", 32, 24),
        ("flux3-image-klein-base", 32, 24),
        ("flux1-dev", 32, 28),
        ("flux2-klein-base-4b", 32, 28),
        ("z-image-turbo", 32, 28),
        ("krea-2-turbo", 32, 28),
        # A smaller machine keeps its own (lower) headroom ceiling: 24 GiB is a cap, not a floor.
        ("flux3-image-klein", 16, 12),
    ],
)
def test_capture_watchdog_ceiling_is_per_variant(
    monkeypatch, tmp_path: Path, variant: str, memory_gib: int, ceiling_gib: int
) -> None:
    """Catches: the FLUX 3 cap applied to every variant, not applied at all, or raising a
    small machine's ceiling above memory_size - 4 GiB."""
    import scripts._capture_latent as cl

    monkeypatch.setattr(cl.mx, "device_info", lambda: {"memory_size": memory_gib * 1024**3})
    monkeypatch.setattr(cl.mx, "set_cache_limit", lambda n: 0)
    monkeypatch.setattr(cl.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(cl.mx, "get_cache_memory", lambda: 0)

    watchdog = cl._install_capture_watchdog(variant, tmp_path)
    watchdog.stop()

    assert watchdog.policy["ceiling_bytes"] == ceiling_gib * 1024**3


def test_capture_watchdog_aborts_explicitly_when_a_memory_sample_fails(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: a sampling exception killing the daemon thread silently and leaving an
    hour-long capture with no memory backstop."""
    _, payloads = _install_capture_watchdog_with_fake_mlx(
        monkeypatch, tmp_path, active_bytes=RuntimeError("metal device gone"), cache_bytes=0
    )

    assert len(payloads) == 1
    assert payloads[0]["reason"] == "sample_error"
    assert "metal device gone" in str(payloads[0]["error"])
    assert "active_memory_bytes" not in payloads[0]


def test_capture_watchdog_bounds_the_cache_pool_and_records_its_policy(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: a capture run under MLX's default (near device-size) cache limit, and a
    polling cadence that regressed to the old 0.5 s."""
    import scripts._capture_latent as cl

    limits: list[int] = []
    monkeypatch.setattr(cl.mx, "device_info", lambda: {"memory_size": 32 * 1024**3})
    monkeypatch.setattr(cl.mx, "set_cache_limit", lambda n: limits.append(n) or 0)
    monkeypatch.setattr(cl.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(cl.mx, "get_cache_memory", lambda: 0)

    watchdog = cl._install_capture_watchdog("flux1-dev", tmp_path)
    watchdog.stop()

    assert limits == [cl._CAPTURE_CACHE_LIMIT_BYTES]
    # Captures run the live generation recipes, so they share the live bound's floor.
    from scripts.run_showcase import _LIVE_CACHE_LIMIT_BYTES

    assert cl._CAPTURE_CACHE_LIMIT_BYTES == _LIVE_CACHE_LIMIT_BYTES
    assert watchdog.policy == {
        "ceiling_bytes": 28 * 1024**3,
        "cache_limit_bytes": cl._CAPTURE_CACHE_LIMIT_BYTES,
        "interval_s": 0.05,
        "wall_budget_s": cl._WALL_BUDGET_S,
    }


def test_capture_watchdog_reports_the_observed_active_plus_cache_peak(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: a capture run that prints its active peak only while the watchdog's own
    reading, active plus cache, came within a few MiB of firing; the high-water marks of the
    sum and of the cache term must both track the samples."""
    import time

    import scripts._capture_latent as cl

    active = iter([1, 5, 2])
    cache = iter([1, 3, 6])
    monkeypatch.setattr(cl.mx, "device_info", lambda: {"memory_size": 32 * 1024**3})
    monkeypatch.setattr(cl.mx, "set_cache_limit", lambda n: 0)
    monkeypatch.setattr(cl.mx, "get_active_memory", lambda: next(active, 2))
    monkeypatch.setattr(cl.mx, "get_cache_memory", lambda: next(cache, 1))

    watchdog = cl._install_capture_watchdog("flux1-dev", tmp_path, interval_s=0.002)
    end = time.monotonic() + 5.0
    while int(watchdog.observed["samples"]) < 3:  # type: ignore[call-overload]
        assert time.monotonic() < end, "watchdog took fewer than 3 samples in 5s"
        time.sleep(0.001)
    watchdog.stop()

    assert watchdog.observed["peak_total_memory_bytes"] == 8
    assert watchdog.observed["peak_cache_memory_bytes"] == 6
    assert watchdog.observed["samples"] >= 3


# ---------------------------------------------------------------------------
# FLUX 3 Image Klein captures (fake model class; a real constructor fails the test)
# ---------------------------------------------------------------------------


def _real_mflux_model_classes() -> dict[str, type]:
    """Every mflux model class `_capture` can construct (Flux1.from_name builds a Flux1)."""
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
    from mflux.models.krea2.variants.txt2img.krea2 import Krea2
    from mflux.models.z_image.variants.z_image import ZImage

    return {
        "Flux1": Flux1,
        "Flux2Klein": Flux2Klein,
        "Flux3Klein": Flux3Klein,
        "ZImage": ZImage,
        "Krea2": Krea2,
    }


def _refuse_real_model(*args: object, **kwargs: object) -> None:
    raise AssertionError("a test reached a real mflux model constructor")


def _refuse_download(*args: object, **kwargs: object) -> None:
    raise AssertionError("a test reached a real weight download")


def _download_entry_points() -> dict[str, tuple[object, str]]:
    """The names a capture can reach a weight download by: huggingface_hub's own
    `snapshot_download`, the copies mflux's model, tokenizer and LoRA loaders bound at import, and
    mlx-taef's converter, which `from_pretrained` imports on each call."""
    import huggingface_hub
    import mflux.models.common.resolution.lora_resolution as lora_resolution
    import mflux.models.common.resolution.path_resolution as path_resolution
    import mflux.models.common.tokenizer.tokenizer_loader as tokenizer_loader

    import mlx_taef.download as taef_download

    return {
        "huggingface_hub": (huggingface_hub, "snapshot_download"),
        "mflux model files": (path_resolution, "snapshot_download"),
        "mflux tokenizer files": (tokenizer_loader, "snapshot_download"),
        "mflux LoRA files": (lora_resolution, "snapshot_download"),
        "mlx-taef weights": (taef_download, "get_or_convert"),
    }


@pytest.fixture(autouse=True)
def _refuse_real_mflux_models(monkeypatch) -> None:
    """Any test here that reaches a real mflux model constructor or a weight download fails on
    the spot.

    A real constructor would download or load gigabytes of weights; the fakes below replace
    the class in its mflux module, so only a routing mistake can reach these guards. The
    guards, not the environment, stop a load: huggingface_hub reads HF_HUB_OFFLINE once at
    import (constants.py:185), so it has to be set on the pytest command line to count.
    """
    for cls in _real_mflux_model_classes().values():
        monkeypatch.setattr(cls, "__init__", _refuse_real_model)
    for owner, name in _download_entry_points().values():
        monkeypatch.setattr(owner, name, _refuse_download)


@pytest.mark.parametrize("name", ["Flux1", "Flux2Klein", "Flux3Klein", "ZImage", "Krea2"])
def test_the_real_model_guard_covers_every_constructor_capture_can_reach(name: str) -> None:
    """Positive control for the guard: without it, a misrouted test would load real weights.
    The identity check runs first, so an unguarded class fails here without being built."""
    cls = _real_mflux_model_classes()[name]
    assert cls.__init__ is _refuse_real_model, f"{name} is not guarded"

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        cls(quantize=None, model_config=None)


@pytest.mark.parametrize(
    "place",
    [
        "huggingface_hub",
        "mflux model files",
        "mflux tokenizer files",
        "mflux LoRA files",
        "mlx-taef weights",
    ],
)
def test_the_download_guard_covers_each_download_a_capture_can_reach(place: str) -> None:
    """Positive control for the listed places, the ones a capture can reach; other download
    functions (`hf_hub_download`) are not guarded. The identity check runs first: calling an
    unguarded one would start the download."""
    owner, name = _download_entry_points()[place]
    assert getattr(owner, name) is _refuse_download, f"{place} is not guarded"

    with pytest.raises(AssertionError, match="real weight download"):
        getattr(owner, name)()


def test_the_download_guard_stops_mflux_and_mlx_taef_loading_weights() -> None:
    """Positive control through the real callers: a guard on `huggingface_hub` alone would miss
    the copy mflux's resolver holds, and one on the wrong mlx-taef module would miss the
    `from_pretrained` lookup. The identity check runs first, so nothing is downloaded here."""
    from mflux.models.common.resolution.path_resolution import PathResolution

    from mlx_taef import TAEF2

    for place, (owner, name) in _download_entry_points().items():
        assert getattr(owner, name) is _refuse_download, f"{place} is not guarded"

    with pytest.raises(AssertionError, match="real weight download"):
        PathResolution.resolve("no-such-org/no-such-model", ["vae/*.safetensors"])
    with pytest.raises(AssertionError, match="real weight download"):
        TAEF2.from_pretrained(include_encoder=False)


class _FakeFlux3Klein:
    """Stands in for mflux's Flux3Klein: records how it was built and what it was asked to run.

    `generate_image` fires the real CallbackRegistry's after-loop subscribers with a packed
    `(1, (H/16)*(W/16), 128)` latent in bfloat16, so a capture that forgets the float32 cast
    shows up. `token_count` overrides the token count to simulate a contract change.
    """

    built: ClassVar[list[dict[str, object]]] = []
    generated: ClassVar[list[dict[str, object]]] = []
    token_count: ClassVar[int | None] = None

    def __init__(self, *, quantize: int | None = None, model_config: object = None) -> None:
        import mlx.core as mx
        from mflux.callbacks.callback_registry import CallbackRegistry

        type(self).built.append({"quantize": quantize, "model_config": model_config})
        self.callbacks = CallbackRegistry()
        self.vae = SimpleNamespace(
            bn=SimpleNamespace(
                running_mean=mx.arange(128, dtype=mx.float32) / 8.0,
                running_var=mx.arange(1, 129, dtype=mx.float32) / 4.0,
            )
        )

    def generate_image(
        self,
        *,
        seed: int,
        prompt: str,
        num_inference_steps: int | None,
        height: int,
        width: int,
        guidance: float | None,
    ) -> None:
        import mlx.core as mx

        type(self).generated.append(
            {
                "seed": seed,
                "prompt": prompt,
                "num_inference_steps": num_inference_steps,
                "height": height,
                "width": width,
                "guidance": guidance,
            }
        )
        tokens = type(self).token_count or (height // 16) * (width // 16)
        latent = (mx.arange(tokens * 128).reshape(1, tokens, 128) / 1000.0).astype(mx.bfloat16)
        for cb in self.callbacks.after_loop_callbacks():
            cb.call_after_loop(seed=seed, prompt=prompt, latents=latent, config=None)


@pytest.fixture
def fake_flux3(monkeypatch) -> type[_FakeFlux3Klein]:
    import mflux.models.flux3.variants.txt2img.flux3_klein as flux3_module

    monkeypatch.setattr(_FakeFlux3Klein, "built", [])
    monkeypatch.setattr(_FakeFlux3Klein, "generated", [])
    monkeypatch.setattr(_FakeFlux3Klein, "token_count", None)
    monkeypatch.setattr(flux3_module, "Flux3Klein", _FakeFlux3Klein)
    return _FakeFlux3Klein


@pytest.mark.parametrize(
    ("variant", "config_name", "steps", "guidance"),
    [
        # mflux 0.24.0 flux3_klein_core.py:149-155: 16 steps for the distilled checkpoint and no
        # guidance at all (supports_guidance=False); 50 steps and GUIDANCE_SCALE 3.5
        # (cli/defaults/defaults.py:15) for Base.
        ("flux3-image-klein", "flux3_image_klein", 16, None),
        ("flux3-image-klein-base", "flux3_image_klein_base", 50, 3.5),
    ],
)
def test_flux3_capture_builds_its_own_config_and_runs_mflux_sampling_defaults(
    fake_flux3, variant: str, config_name: str, steps: int, guidance: float | None
) -> None:
    """Catches: Base captured with the distilled checkpoint (or the reverse), and a recipe that
    differs from what mflux itself runs for that checkpoint."""
    from mflux.models.common.config.model_config import ModelConfig
    from scripts._capture_latent import _capture

    _capture(
        variant=variant,
        prompt="a red apple on a wooden table",
        seed=42,
        height=512,
        width=512,
        num_steps=None,
        guidance=None,
    )

    assert len(fake_flux3.built) == 1
    assert fake_flux3.built[0]["model_config"] is getattr(ModelConfig, config_name)()
    assert fake_flux3.generated == [
        {
            "seed": 42,
            "prompt": "a red apple on a wooden table",
            "num_inference_steps": steps,
            "height": 512,
            "width": 512,
            "guidance": guidance,
        }
    ]


def test_flux3_capture_returns_the_packed_float32_latent_size_and_bn_stats(fake_flux3) -> None:
    """Catches: the latent saved in bf16 or unpacked, a missing height/width, or BN stats taken
    from somewhere other than the model's own VAE."""
    import mlx.core as mx
    import numpy as np
    from scripts._capture_latent import _capture

    arrays = _capture(
        variant="flux3-image-klein",
        prompt="p",
        seed=1,
        height=256,
        width=384,
        num_steps=None,
        guidance=None,
    )

    assert set(arrays) == {"latent", "bn_mean", "bn_var", "height", "width"}
    assert arrays["latent"].shape == (1, 16 * 24, 128)
    assert arrays["latent"].dtype == mx.float32
    assert arrays["height"].tolist() == [256]
    assert arrays["width"].tolist() == [384]
    np.testing.assert_array_equal(np.array(arrays["bn_mean"]), np.arange(128) / 8.0)
    np.testing.assert_array_equal(np.array(arrays["bn_var"]), np.arange(1, 129) / 4.0)


def test_flux3_capture_refuses_a_latent_with_the_wrong_token_count(fake_flux3) -> None:
    """Catches: saving a latent whose token count does not match the requested size (an mflux
    contract change), which every later decode would misread."""
    from scripts._capture_latent import _capture

    fake_flux3.token_count = 1000
    with pytest.raises(RuntimeError, match="1000"):
        _capture(
            variant="flux3-image-klein",
            prompt="p",
            seed=1,
            height=512,
            width=512,
            num_steps=None,
            guidance=None,
        )


def test_flux3_capture_runs_bf16_by_default_and_honours_quantize_8(fake_flux3, tmp_path) -> None:
    """Catches: FLUX 3 silently captured at the older variants' 4-bit default, and a `--quantize`
    flag that never reaches the model."""
    from scripts import _capture_latent

    with patch.object(_capture_latent, "_install_memory_caps"):
        assert (
            _capture_latent.main(["--variant", "flux3-image-klein", "--out-dir", str(tmp_path)])
            == 0
        )
        assert (
            _capture_latent.main(
                ["--variant", "flux3-image-klein", "--out-dir", str(tmp_path), "--quantize", "8"]
            )
            == 0
        )

    assert [b["quantize"] for b in fake_flux3.built] == [None, 8]


def test_main_writes_family_and_recipe_into_the_flux3_latent_file(fake_flux3, tmp_path) -> None:
    """Catches: a FLUX 3 latent file that does not say which family made it (the full-VAE
    reference would then decode it as FLUX.2 Klein), or one whose recipe cannot be read back."""
    import mlx.core as mx
    from scripts import _capture_latent

    with patch.object(_capture_latent, "_install_memory_caps"):
        code = _capture_latent.main(
            ["--variant", "flux3-image-klein-base", "--out-dir", str(tmp_path), "--seed", "7"]
        )

    assert code == 0
    target = tmp_path / "flux3_image_klein_base.safetensors"
    arrays, metadata = mx.load(str(target), return_metadata=True)
    assert arrays["latent"].shape == (1, 1024, 128)
    assert arrays["latent"].dtype == mx.float32
    assert metadata["family"] == "flux3-image-klein-base"
    assert metadata["variant"] == "flux3-image-klein-base"
    assert metadata["seed"] == "7"
    assert metadata["num_steps"] == "50"
    assert metadata["guidance"] == "3.5"
    assert metadata["quantize"] == "bf16"
    sidecar = (tmp_path / "flux3_image_klein_base.safetensors.sha256").read_text()
    assert sidecar.split()[0] == hashlib.sha256(target.read_bytes()).hexdigest()


def test_main_records_no_guidance_for_the_distilled_flux3_checkpoint(fake_flux3, tmp_path) -> None:
    """Catches: the record naming a guidance value mflux never applied (distilled FLUX 3 has none)."""
    import mlx.core as mx
    from scripts import _capture_latent

    with patch.object(_capture_latent, "_install_memory_caps"):
        _capture_latent.main(["--variant", "flux3-image-klein", "--out-dir", str(tmp_path)])

    _, metadata = mx.load(str(tmp_path / "flux3_image_klein.safetensors"), return_metadata=True)
    assert metadata["family"] == "flux3-image-klein"
    assert metadata["num_steps"] == "16"
    assert metadata["guidance"] == "none"


def test_guidance_is_refused_for_the_distilled_flux3_checkpoint_before_any_build(
    fake_flux3, tmp_path
) -> None:
    """Catches: `--guidance 2.0 --variant flux3-image-klein` accepted and written into the
    latent file as 2.0 while mflux ran with none (flux3_klein_core.py:149-155)."""
    from scripts import _capture_latent

    with (
        patch.object(_capture_latent, "_install_memory_caps") as caps,
        pytest.raises(SystemExit),
    ):
        _capture_latent.main(
            ["--variant", "flux3-image-klein", "--out-dir", str(tmp_path), "--guidance", "2.0"]
        )
    assert fake_flux3.built == []
    assert caps.call_count == 0
    assert list(tmp_path.iterdir()) == []


def test_capture_refuses_guidance_for_the_distilled_flux3_checkpoint(fake_flux3) -> None:
    """Catches: a direct `_capture` call building the model with a guidance mflux drops."""
    from scripts._capture_latent import _capture

    with pytest.raises(ValueError, match="guidance"):
        _capture(
            variant="flux3-image-klein",
            prompt="p",
            seed=1,
            height=256,
            width=256,
            num_steps=None,
            guidance=2.0,
        )
    assert fake_flux3.built == []


def test_guidance_is_refused_for_z_image_turbo_before_any_build(tmp_path, capsys) -> None:
    """Catches: `--guidance 2.0 --variant z-image-turbo` accepted and written into the latent
    file as 2.0 while mflux 0.24 forced 0.0 for the distilled Turbo checkpoint
    (z_image.py:70-72, supports_guidance=False)."""
    from scripts import _capture_latent

    with (
        patch.object(_capture_latent, "_install_memory_caps") as caps,
        pytest.raises(SystemExit) as exited,
    ):
        _capture_latent.main(
            ["--variant", "z-image-turbo", "--out-dir", str(tmp_path), "--guidance", "2.0"]
        )
    assert exited.value.code == 2
    assert "z-image-turbo runs without guidance; drop --guidance" in capsys.readouterr().err
    assert caps.call_count == 0
    assert list(tmp_path.iterdir()) == []


def test_z_image_turbo_recipe_refuses_a_guidance_override_and_keeps_its_default() -> None:
    """Catches: the refusal living only in `main`, so a direct `_capture` call builds the model
    with a guidance mflux drops; or the refusal also catching the default (no override), which
    would stop every Turbo capture."""
    from scripts._capture_latent import _resolve_recipe

    with pytest.raises(ValueError, match="z-image-turbo runs without guidance"):
        _resolve_recipe("z-image-turbo", None, 2.0, None)
    assert _resolve_recipe("z-image-turbo", None, None, None) == (4, 0.0, 4)


def test_guidance_override_still_runs_and_is_recorded_for_flux3_base(fake_flux3, tmp_path) -> None:
    """Catches: the distilled-only refusal also refusing Base, which does apply guidance."""
    import mlx.core as mx
    from scripts import _capture_latent

    with patch.object(_capture_latent, "_install_memory_caps"):
        code = _capture_latent.main(
            ["--variant", "flux3-image-klein-base", "--out-dir", str(tmp_path), "--guidance", "2.0"]
        )

    assert code == 0
    assert fake_flux3.generated[0]["guidance"] == 2.0
    _, metadata = mx.load(
        str(tmp_path / "flux3_image_klein_base.safetensors"), return_metadata=True
    )
    assert metadata["guidance"] == "2.0"


@pytest.mark.parametrize(
    ("variant", "ceiling"), [("flux3-image-klein", "25769803776"), ("flux1-dev", "30064771072")]
)
def test_main_records_the_watchdog_ceiling_in_the_latent_metadata(
    monkeypatch, tmp_path: Path, variant: str, ceiling: str
) -> None:
    """Catches: a latent file that cannot say which memory ceiling its capture ran under
    (24 GiB for FLUX 3, 28 GiB otherwise, on a 32 GiB device)."""
    import mlx.core as mx
    import scripts._capture_latent as cl

    monkeypatch.setattr(cl.mx, "device_info", lambda: {"memory_size": 32 * 1024**3})

    def _fake_capture(**kwargs: object) -> dict[str, mx.array]:
        return {"latent": mx.zeros((1, 4, 128)), "height": mx.array([32], dtype=mx.int32)}

    with (
        patch.object(cl, "_capture", side_effect=_fake_capture),
        patch.object(cl, "_install_memory_caps"),
    ):
        assert cl.main(["--variant", variant, "--out-dir", str(tmp_path)]) == 0

    _, metadata = mx.load(
        str(tmp_path / f"{variant.replace('-', '_')}.safetensors"), return_metadata=True
    )
    assert metadata["watchdog_ceiling_bytes"] == ceiling


def test_main_tags_a_new_flux2_klein_capture_with_its_family(tmp_path: Path) -> None:
    """Catches: a FLUX.2 Klein capture written without the family field, so a run that mixes
    families cannot tell the files apart without guessing from the absence of a field."""
    import mlx.core as mx
    from scripts import _capture_latent

    def _fake_capture(**kwargs: object) -> dict[str, mx.array]:
        return {
            "latent": mx.zeros((1, 1024, 128)),
            "height": mx.array([512], dtype=mx.int32),
            "width": mx.array([512], dtype=mx.int32),
        }

    with (
        patch.object(_capture_latent, "_capture", side_effect=_fake_capture),
        patch.object(_capture_latent, "_install_memory_caps"),
    ):
        _capture_latent.main(["--variant", "flux2-klein-base-4b", "--out-dir", str(tmp_path)])

    _, metadata = mx.load(str(tmp_path / "flux2_klein_base_4b.safetensors"), return_metadata=True)
    assert metadata["family"] == "flux2-klein"
    assert metadata["quantize"] == "4"


def test_quantize_is_refused_for_the_variants_that_always_run_at_4_bits(tmp_path: Path) -> None:
    """Catches: `--quantize 8 --variant flux1-dev` accepted, recorded as 8 bits in the latent
    file, and then run at the hardcoded 4 bits anyway."""
    from scripts import _capture_latent

    with (
        patch.object(_capture_latent, "_capture") as capture,
        patch.object(_capture_latent, "_install_memory_caps"),
        pytest.raises(SystemExit),
    ):
        _capture_latent.main(
            ["--variant", "flux1-dev", "--out-dir", str(tmp_path), "--quantize", "8"]
        )
    assert capture.call_count == 0
    assert list(tmp_path.iterdir()) == []
