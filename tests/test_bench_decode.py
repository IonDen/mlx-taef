"""Plumbing tests for scripts/bench_decode.py.

MLX-heavy paths mocked at the network/model-load boundary. Sentinel
parsing, JSON schema, dispatch table run for real.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import pytest


def test_steady_state_measurement_warms_before_reset_and_timer(monkeypatch) -> None:
    import mlx.core as mx
    import scripts.bench_decode as bench

    events: list[str] = []
    calls = 0

    def _decode() -> str:
        nonlocal calls
        calls += 1
        events.append(f"decode-{calls}")
        return f"image-{calls}"

    monkeypatch.setattr(mx, "eval", lambda image: events.append(f"eval-{image}"))
    monkeypatch.setattr(mx, "reset_peak_memory", lambda: events.append("reset"))
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 2 * 1024**3)
    times = iter([10.0, 10.25])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(times))

    image, elapsed_s, peak_gb = bench._measure_steady_state(_decode)

    assert events == ["decode-1", "eval-image-1", "reset", "decode-2", "eval-image-2"]
    assert image == "image-2"
    assert elapsed_s == 0.25
    assert peak_gb == 2.0


def test_argparse_orchestrator_mode() -> None:
    from scripts.bench_decode import _build_argparser

    parser = _build_argparser()
    args = parser.parse_args(
        [
            "--latent",
            "/tmp/x.safetensors",
            "--condition",
            "taef2",
            "--reps",
            "5",
        ]
    )
    assert args.latent == Path("/tmp/x.safetensors")
    assert args.condition == "taef2"
    assert args.reps == 5
    assert not args.worker_mode


def test_argparse_worker_mode() -> None:
    from scripts.bench_decode import _build_argparser

    parser = _build_argparser()
    args = parser.parse_args(
        [
            "--worker-mode",
            "--latent",
            "/tmp/x.safetensors",
            "--condition",
            "taef2",
            "--rep",
            "0",
            "--save-to",
            "/tmp/out.webp",
            "--applied-cap-gb",
            "2",
        ]
    )
    assert args.worker_mode
    assert args.rep == 0
    assert args.save_to == Path("/tmp/out.webp")
    assert args.applied_cap_gb == 2


def test_sentinel_emission_is_first_of_line() -> None:
    from scripts.bench_decode import _emit_sentinel

    result = {
        "condition": "taef2",
        "rep": 0,
        "elapsed_s": 0.1,
        "peak_memory_gb": 1.5,
        "applied_cap_gb": 2,
        "image_path": "/tmp/out.webp",
    }
    line = _emit_sentinel(result)
    assert line.startswith("::BENCH_RESULT::")
    assert "\n" not in line  # one-liner
    payload = json.loads(line[len("::BENCH_RESULT::") :])
    assert payload == result


def test_parse_sentinel_extracts_first_of_line(tmp_path: Path) -> None:
    from scripts.bench_decode import _parse_worker_stdout

    stdout = "\n".join(
        [
            "Loading model...",
            "Decode: 0.094s",
            "::BENCH_RESULT::" + json.dumps({"condition": "taef2", "rep": 0, "elapsed_s": 0.094}),
            "Done.",
        ]
    )
    parsed = _parse_worker_stdout(stdout)
    assert parsed["condition"] == "taef2"
    assert parsed["rep"] == 0


def test_parse_sentinel_ignores_mid_line_occurrences() -> None:
    """The sentinel string can appear inside a debug print without being
    a sentinel — parser must require line-start."""
    from scripts.bench_decode import _parse_worker_stdout

    stdout = "\n".join(
        [
            "Debug log mentioning ::BENCH_RESULT:: in passing",
            "::BENCH_RESULT::" + json.dumps({"condition": "taef2", "rep": 0, "elapsed_s": 0.094}),
        ]
    )
    parsed = _parse_worker_stdout(stdout)
    assert parsed["rep"] == 0  # picked the line-start one


def test_parse_sentinel_raises_on_multiple_sentinels() -> None:
    """Deliberate divergence from mlx-teacache: exactly one sentinel per
    worker. Multiple is a contract violation."""
    from scripts.bench_decode import _parse_worker_stdout

    from mlx_taef.errors import TaefError

    stdout = "\n".join(
        [
            "::BENCH_RESULT::" + json.dumps({"condition": "taef2", "rep": 0}),
            "::BENCH_RESULT::" + json.dumps({"condition": "taef2", "rep": 0}),
        ]
    )
    with pytest.raises(TaefError, match="multiple sentinels"):
        _parse_worker_stdout(stdout)


def test_parse_sentinel_raises_on_missing_sentinel() -> None:
    from scripts.bench_decode import _parse_worker_stdout

    from mlx_taef.errors import TaefError

    stdout = "Just some output, no sentinel."
    with pytest.raises(TaefError, match="no sentinel"):
        _parse_worker_stdout(stdout)


def test_orchestrator_dispatch_per_condition_cap_split() -> None:
    """TAEF worker gets variant memory cap; full-VAE worker gets FULL_VAE_CAP_GB."""
    from scripts.bench_decode import _resolve_cap_gb

    assert _resolve_cap_gb(condition="taef2") == 2
    assert _resolve_cap_gb(condition="taef1") == 1
    assert _resolve_cap_gb(condition="vanilla_vae", flux_variant="flux1-dev") == 6
    assert _resolve_cap_gb(condition="vanilla_vae", flux_variant="flux2-klein-base-4b") == 12


def test_resolve_cap_gb_raises_on_unknown_condition() -> None:
    """The success paths are covered above; the unknown-condition guard at the
    bottom of _resolve_cap_gb must raise TaefError, not fall through / return None."""
    from scripts.bench_decode import _resolve_cap_gb

    from mlx_taef.errors import TaefError

    with pytest.raises(TaefError, match="unknown condition"):
        _resolve_cap_gb(condition="totally-bogus")


def test_orchestrator_rejects_partial_rep_sample_after_attempting_all_reps() -> None:
    """A release median must never be computed from an undersized survivor sample."""
    from scripts.bench_decode import _run_orchestrator

    from mlx_taef.errors import TaefError

    with patch("scripts.bench_decode._run_one_rep") as mock_rep:
        # Rep 0 fails, rep 1 succeeds, rep 2 succeeds.
        mock_rep.side_effect = [
            {"condition": "taef2", "rep": 0, "status": "failed", "error": "OOM"},
            {"condition": "taef2", "rep": 1, "elapsed_s": 0.1, "peak_memory_gb": 1.5},
            {"condition": "taef2", "rep": 2, "elapsed_s": 0.1, "peak_memory_gb": 1.5},
        ]
        with pytest.raises(TaefError, match=r"1 of 3 reps failed.*OOM"):
            _run_orchestrator(
                latent_path=Path("/tmp/x.safetensors"),
                condition="taef2",
                reps=3,
                save_dir=Path("/tmp"),
            )

    assert mock_rep.call_count == 3


def test_orchestrator_exits_nonzero_if_all_reps_fail() -> None:
    """All reps failed → orchestrator must surface the failure."""
    from scripts.bench_decode import _run_orchestrator

    from mlx_taef.errors import TaefError

    with patch("scripts.bench_decode._run_one_rep") as mock_rep:
        mock_rep.side_effect = [
            {"condition": "taef2", "rep": i, "status": "failed", "error": "boom"} for i in range(3)
        ]
        with pytest.raises(TaefError, match="all reps failed"):
            _run_orchestrator(
                latent_path=Path("/tmp/x.safetensors"),
                condition="taef2",
                reps=3,
                save_dir=Path("/tmp"),
            )


def test_cap_gb_override_threads_through_to_worker() -> None:
    """`--cap-gb` on run_showcase must reach the worker via the orchestrator,
    not get silently dropped (codex audit finding #5)."""
    from scripts.bench_decode import _run_orchestrator

    with patch("scripts.bench_decode._run_one_rep") as mock_rep:
        mock_rep.return_value = {
            "condition": "taef2",
            "rep": 0,
            "elapsed_s": 0.1,
            "peak_memory_gb": 1.5,
        }
        result = _run_orchestrator(
            latent_path=Path("/tmp/x.safetensors"),
            condition="taef2",
            reps=1,
            save_dir=Path("/tmp"),
            cap_gb_override=4,
        )
    assert result["applied_cap_gb"] == 4
    # Verify _run_one_rep was called with the override, not the default (taef2=2)
    _, kwargs = mock_rep.call_args
    assert kwargs["cap_gb"] == 4


def test_resolve_cap_gb_zimage_uses_registry_hint() -> None:
    from scripts.bench_decode import _resolve_cap_gb

    assert _resolve_cap_gb(condition="zimage") == 1  # KERNELS["zimage"].memory_cap_hint_gb


def test_decode_zimage_returns_uint8_nhwc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression guard: the zimage decode thunk must return decode_image() directly (uint8
    NHWC), NOT pass it through _decoded_to_uint8_nhwc (which would transpose/renormalize to
    garbage). _prep_zimage builds the thunk; calling it runs the decode."""
    from pathlib import Path

    import mlx.core as mx
    from scripts.bench_decode import _prep_zimage

    from mlx_taef import ZImage

    weights = Path("tests/converted/taef1_decoder.safetensors")
    real = ZImage.from_pretrained_local(weights)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real))
    decode_fn = _prep_zimage(mx.zeros((16, 1, 8, 8)), 64, 64)
    out = decode_fn()
    assert out.shape == (1, 64, 64, 3)
    assert out.dtype == mx.uint8


def test_malformed_sentinel_json_marks_rep_failed_not_aborted() -> None:
    """Codex audit / subprocess reviewer finding #2: a json.JSONDecodeError
    in the worker's sentinel must NOT abort the entire orchestrator —
    it should be re-raised as TaefError and turned into a failed-rep
    record by _run_one_rep."""
    import subprocess

    from scripts.bench_decode import _parse_worker_stdout

    from mlx_taef.errors import TaefError

    # Direct test of _parse_worker_stdout
    stdout = "some logs\n::BENCH_RESULT::{not json at all\nbye\n"
    with pytest.raises(TaefError, match="malformed sentinel JSON"):
        _parse_worker_stdout(stdout)

    # And via _run_one_rep — make sure it's converted to a failed dict
    from scripts.bench_decode import _run_one_rep

    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")
    with patch("scripts.bench_decode.subprocess.run", return_value=fake_proc):
        result = _run_one_rep(
            latent_path=Path("/tmp/x"),
            condition="taef2",
            flux_variant="flux2-klein-base-4b",
            rep=0,
            save_to=Path("/tmp/out.webp"),
            cap_gb=2,
        )
    assert result["status"] == "failed"
    assert "malformed sentinel JSON" in result["error"]


def test_repo_relative_maps_artifact_paths_and_foreign_paths(tmp_path: Path) -> None:
    from scripts.bench_decode import _REPO_ROOT, _repo_relative

    inside = _REPO_ROOT / "_artifacts" / "showcase" / "taef2" / "taef" / "taef2_rep0.webp"
    assert _repo_relative(inside) == "_artifacts/showcase/taef2/taef/taef2_rep0.webp"

    outside = tmp_path / "elsewhere" / "out.webp"
    assert _repo_relative(outside) == "out.webp"


def test_worker_main_clears_stale_watchdog_abort_artifact_before_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a rep that crashes for a REAL reason must not be misreported by
    _run_one_rep as a watchdog abort just because a PRIOR rep's stale abort artifact
    still exists at the same save-to path (save-to paths are reused across bench runs).
    _worker_main must clear any pre-existing artifact before doing any real work, so
    presence of the file after a nonzero exit always means THIS rep's watchdog fired."""
    import argparse

    import mlx.core as mx
    import scripts.bench_decode as bench
    import scripts.run_showcase as run_showcase

    latent_file = tmp_path / "latent.safetensors"
    mx.save_safetensors(
        str(latent_file),
        {
            "latent": mx.zeros((1, 2, 2, 16)),
            "height": mx.array(16),
            "width": mx.array(16),
        },
    )
    save_to = tmp_path / "out.webp"
    abort_path = bench._watchdog_abort_path(save_to)
    abort_path.parent.mkdir(parents=True, exist_ok=True)
    abort_path.write_text(
        json.dumps({"status": "aborted", "reason": "memory_ceiling", "rep": "stale-prior-rep"})
    )

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 0, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: 1)
    monkeypatch.setattr(run_showcase, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())

    def _boom(latent: object, h: object, w: object) -> None:
        raise ValueError("boom: real crash, not a watchdog abort")

    monkeypatch.setattr(bench, "_prep_taef1", _boom)

    args = argparse.Namespace(
        condition="taef1",
        rep=0,
        latent=latent_file,
        save_to=save_to,
        applied_cap_gb=1,
        flux_variant="flux1-dev",
    )

    with pytest.raises(ValueError, match="boom: real crash"):
        bench._worker_main(args)

    assert not abort_path.exists()


def test_worker_main_routes_through_steady_state_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """_worker_main must time via _measure_steady_state (warmup included), not inline."""
    import argparse

    import mlx.core as mx
    import scripts.bench_decode as bench

    latent_file = tmp_path / "latent.safetensors"
    mx.save_safetensors(
        str(latent_file),
        {
            "latent": mx.zeros((1, 2, 2, 16)),
            "height": mx.array(16),
            "width": mx.array(16),
        },
    )

    def _fake_decode() -> str:
        return "IMG"

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 0, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    measured: list[object] = []
    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: 1)
    # Offline test: must not spin up a real _install_live_watchdog thread (which reads real
    # mx.device_info() and starts a live daemon thread) — mirrors
    # test_vs_vae_worker_installs_active_memory_watchdog in tests/test_run_showcase.py.
    monkeypatch.setattr(
        "scripts.run_showcase._install_live_watchdog", lambda *a, **kw: _FakeWatchdog()
    )
    monkeypatch.setattr(bench, "_prep_taef1", lambda latent, h, w: _fake_decode)
    monkeypatch.setattr(
        bench,
        "_measure_steady_state",
        lambda decode_fn: measured.append(decode_fn) or ("IMG", 0.25, 2.0),
    )
    monkeypatch.setattr(bench, "_save_webp", lambda image, target: None)

    args = argparse.Namespace(
        condition="taef1",
        rep=0,
        latent=latent_file,
        save_to=tmp_path / "out.webp",
        applied_cap_gb=1,
        flux_variant="flux1-dev",
    )

    assert bench._worker_main(args) == 0
    assert measured == [_fake_decode]
    assert '"elapsed_s": 0.25' in capsys.readouterr().out


def test_worker_wall_budget_stays_strictly_under_subprocess_timeout() -> None:
    """The watchdog's wall arm is a backstop under the subprocess timeout — if the two
    budgets are equal or the watchdog's is longer, the subprocess.run(timeout=...) always
    fires first and `reason="wall_budget"` is unreachable in practice."""
    from scripts.bench_decode import _SUBPROCESS_TIMEOUT_S, _worker_wall_budget_s

    for condition, timeout_s in _SUBPROCESS_TIMEOUT_S.items():
        budget_s = _worker_wall_budget_s(condition)
        assert budget_s < timeout_s


def test_worker_main_installs_watchdog_with_condition_scoped_wall_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_worker_main must pass an explicit wall_budget_s under this condition's subprocess
    timeout, not the run_showcase default (3300s) which sits far above every
    _SUBPROCESS_TIMEOUT_S entry and makes the wall arm dead."""
    import argparse

    import mlx.core as mx
    import scripts.bench_decode as bench

    latent_file = tmp_path / "latent.safetensors"
    mx.save_safetensors(
        str(latent_file),
        {
            "latent": mx.zeros((1, 2, 2, 16)),
            "height": mx.array(16),
            "width": mx.array(16),
        },
    )

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 0, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    install_calls: list[dict[str, object]] = []

    def _fake_install(result_path: Path, scenario: str, **kwargs: object) -> _FakeWatchdog:
        install_calls.append(kwargs)
        return _FakeWatchdog()

    monkeypatch.setattr("scripts.run_showcase._install_live_watchdog", _fake_install)
    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: 1)
    monkeypatch.setattr(bench, "_prep_taef1", lambda latent, h, w: lambda: "IMG")
    monkeypatch.setattr(bench, "_measure_steady_state", lambda decode_fn: ("IMG", 0.25, 2.0))
    monkeypatch.setattr(bench, "_save_webp", lambda image, target: None)

    args = argparse.Namespace(
        condition="taef1",
        rep=0,
        latent=latent_file,
        save_to=tmp_path / "out.webp",
        applied_cap_gb=1,
        flux_variant="flux1-dev",
    )

    assert bench._worker_main(args) == 0
    assert [c["wall_budget_s"] for c in install_calls] == [bench._worker_wall_budget_s("taef1")]


def test_prep_taef2_decodes_the_normalized_latent(monkeypatch) -> None:
    """The TAEF2 bench condition must measure the domain the library ships.

    Catches: the bench re-applying the Flux2VAE batch-norm inverse (the pre-0.8.2 recipe), which
    would time and score a different image than `LivePreviewCallback` produces by default.
    """
    import mlx.core as mx
    import numpy as np
    import scripts.bench_decode as bench

    from mlx_taef.api import TAEF2
    from mlx_taef.integrations.mflux import unpack_flux2_latent

    seen: dict[str, object] = {}

    class _FakeTaef2:
        def decode_image(self, nhwc: mx.array) -> mx.array:
            seen["nhwc"] = nhwc
            return nhwc

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(lambda cls, **kw: _FakeTaef2()))

    packed = mx.arange(2 * 3 * 128).reshape(1, 6, 128).astype(mx.float32)
    bench._prep_taef2(packed, 32, 48)()

    expected = unpack_flux2_latent(packed, latent_height=2, latent_width=3)
    assert np.array_equal(np.array(seen["nhwc"]), np.array(expected))


def test_worker_main_passes_a_measurement_preserving_cache_bound_to_the_watchdog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: the decode-rep worker inheriting the live workers' 2 GiB cache bound. The
    full-VAE reps peak at ~3.7 GiB, so a pool smaller than that evicts buffers between the
    warmup and the timed decode and shifts the committed steady-state timings; the bench
    bound must cover that peak while still leaving the 28 GiB ceiling reachable."""
    import argparse

    import mlx.core as mx
    import scripts.bench_decode as bench

    latent_file = tmp_path / "latent.safetensors"
    mx.save_safetensors(
        str(latent_file),
        {"latent": mx.zeros((1, 2, 2, 16)), "height": mx.array(16), "width": mx.array(16)},
    )

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 4 * 1024**3, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    install_calls: list[dict[str, object]] = []

    def _fake_install(result_path: Path, scenario: str, **kwargs: object) -> _FakeWatchdog:
        install_calls.append(kwargs)
        return _FakeWatchdog()

    monkeypatch.setattr("scripts.run_showcase._install_live_watchdog", _fake_install)
    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: 1)
    monkeypatch.setattr(bench, "_prep_taef1", lambda latent, h, w: lambda: "IMG")
    monkeypatch.setattr(bench, "_measure_steady_state", lambda decode_fn: ("IMG", 0.25, 2.0))
    monkeypatch.setattr(bench, "_save_webp", lambda image, target: None)

    args = argparse.Namespace(
        condition="taef1",
        rep=0,
        latent=latent_file,
        save_to=tmp_path / "out.webp",
        applied_cap_gb=1,
        flux_variant="flux1-dev",
    )

    assert bench._worker_main(args) == 0
    assert install_calls[0]["cache_limit_bytes"] == bench._BENCH_CACHE_LIMIT_BYTES
    # The heaviest rep in the committed report peaks at 3.7 GiB active; the pool of freed
    # transients after its warmup cannot exceed that, so a bound at or above it keeps the pool.
    assert bench._BENCH_CACHE_LIMIT_BYTES >= 3.7 * 1024**3
    assert bench._BENCH_CACHE_LIMIT_BYTES <= 8 * 1024**3


def test_worker_main_records_the_watchdog_policy_in_the_sentinel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches: a rep result that states the wired cap it ran under but not the cache bound
    or the polling cadence, so the committed report cannot reproduce the run's policy."""
    import argparse

    import mlx.core as mx
    import scripts.bench_decode as bench

    latent_file = tmp_path / "latent.safetensors"
    mx.save_safetensors(
        str(latent_file),
        {"latent": mx.zeros((1, 2, 2, 16)), "height": mx.array(16), "width": mx.array(16)},
    )

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 4 * 1024**3, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {"peak_total_memory_bytes": 7}

        def stop(self) -> None:
            pass

    monkeypatch.setattr(
        "scripts.run_showcase._install_live_watchdog", lambda *a, **kw: _FakeWatchdog()
    )
    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: 1)
    monkeypatch.setattr(bench, "_prep_taef1", lambda latent, h, w: lambda: "IMG")
    monkeypatch.setattr(bench, "_measure_steady_state", lambda decode_fn: ("IMG", 0.25, 2.0))
    monkeypatch.setattr(bench, "_save_webp", lambda image, target: None)

    args = argparse.Namespace(
        condition="taef1",
        rep=0,
        latent=latent_file,
        save_to=tmp_path / "out.webp",
        applied_cap_gb=1,
        flux_variant="flux1-dev",
    )
    assert bench._worker_main(args) == 0
    payload = bench._parse_worker_stdout(capsys.readouterr().out)
    assert payload["watchdog"] == {"cache_limit_bytes": 4 * 1024**3, "interval_s": 0.05}
    assert payload["watchdog_observed"] == {"peak_total_memory_bytes": 7}


def test_run_orchestrator_carries_the_watchdog_policy_and_observed_peaks_into_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: `_run_orchestrator` rebuilding the condition block from named keys and dropping the
    per-rep watchdog policy and observed active+cache peak, so the committed report never
    learns how close the reps came to the ceiling."""
    import scripts.bench_decode as bench

    reps = [
        {
            "status": "ok",
            "elapsed_s": 0.1 * (i + 1),
            "peak_memory_gb": 1.0,
            "installed_cap_gb": 4,
            "image_path": "x.webp",
            "watchdog": {"cache_limit_bytes": 4 * 1024**3, "interval_s": 0.05},
            "watchdog_observed": {"peak_total_memory_bytes": (i + 1) * 1024**3},
        }
        for i in range(3)
    ]
    monkeypatch.setattr(bench, "_run_one_rep", lambda **kw: reps[kw["rep"]])

    block = bench._run_orchestrator(
        latent_path=tmp_path / "l.safetensors", condition="taef1", reps=3, save_dir=tmp_path
    )

    assert block["watchdog"] == {"cache_limit_bytes": 4 * 1024**3, "interval_s": 0.05}
    assert block["per_rep_peak_total_memory_gb"] == [1.0, 2.0, 3.0]
    assert block["max_peak_total_memory_gb"] == 3.0


def test_run_one_rep_abort_message_names_cache_total_and_error(tmp_path: Path, monkeypatch) -> None:
    """Catches: `_run_one_rep` formatting only active and ceiling from the abort artifact, so
    a cache-driven breach reads as a non-breach and a `sample_error` never shows its cause."""
    import subprocess

    from scripts.bench_decode import _run_one_rep, _watchdog_abort_path

    save_to = tmp_path / "rep0.webp"
    abort_path = _watchdog_abort_path(save_to)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(args=[], returncode=70, stdout="", stderr=""),
    )
    abort_path.write_text(
        json.dumps(
            {
                "status": "aborted",
                "reason": "memory_ceiling",
                "active_memory_bytes": 20,
                "cache_memory_bytes": 9,
                "total_memory_bytes": 29,
                "ceiling_bytes": 28,
                "elapsed_s": 1.5,
            }
        )
    )
    result = _run_one_rep(
        latent_path=tmp_path / "l.safetensors",
        condition="taef1",
        flux_variant="flux1-dev",
        rep=0,
        save_to=save_to,
        cap_gb=1,
    )
    assert result["status"] == "failed"
    assert "cache=9 bytes" in result["error"]
    assert "total=29 bytes" in result["error"]

    abort_path.write_text(
        json.dumps({"status": "aborted", "reason": "sample_error", "error": "RuntimeError: gone"})
    )
    result = _run_one_rep(
        latent_path=tmp_path / "l.safetensors",
        condition="taef1",
        flux_variant="flux1-dev",
        rep=0,
        save_to=save_to,
        cap_gb=1,
    )
    assert "RuntimeError: gone" in result["error"]


# ---------------------------------------------------------------------------
# FLUX 3 Image Klein full-VAE reference (fake model class)
# ---------------------------------------------------------------------------


def _real_mflux_model_classes() -> dict[str, type]:
    """Every mflux model class a bench prep can construct (Flux1.from_name builds a Flux1)."""
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
    from mflux.models.z_image.variants.z_image import ZImage

    return {"Flux1": Flux1, "Flux2Klein": Flux2Klein, "Flux3Klein": Flux3Klein, "ZImage": ZImage}


def _taef_classes() -> dict[str, type]:
    """Every TAEF class a bench prep loads through `from_pretrained` (a Hub download)."""
    from mlx_taef import TAEF1, TAEF2, ZImage

    return {"TAEF1": TAEF1, "TAEF2": TAEF2, "ZImage": ZImage}


def _refuse_real_model(*args: object, **kwargs: object) -> None:
    raise AssertionError("a test reached a real mflux model constructor")


@pytest.fixture(autouse=True)
def _refuse_real_mflux_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any test here that reaches a real model constructor or a TAEF `from_pretrained` fails on
    the spot; a test that needs one patches its own fake over the guard. The guards, not the
    environment, stop a load: huggingface_hub reads HF_HUB_OFFLINE once at import
    (constants.py:185), so it has to be set on the pytest command line to count."""
    for cls in _real_mflux_model_classes().values():
        monkeypatch.setattr(cls, "__init__", _refuse_real_model)
    for cls in _taef_classes().values():
        monkeypatch.setattr(cls, "from_pretrained", classmethod(_refuse_real_model))
    for cls, name in _real_weight_loaders():
        monkeypatch.setattr(cls, name, staticmethod(_refuse_real_model))


def _real_weight_loaders() -> list[tuple[type, str]]:
    """The mflux weight seams of the VAE-only references: the loaders they call and
    `PathResolution.resolve`, which can download and must never be reached. The real Flux2VAE
    constructor is guarded through `__init__` below."""
    from mflux.models.common.resolution.path_resolution import PathResolution
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader

    return [
        (WeightLoader, "load_single"),
        (WeightApplier, "apply_and_quantize_single"),
        (PathResolution, "resolve"),
        (WeightLoader, "load_single_local"),
    ]


@pytest.fixture(autouse=True)
def _refuse_a_real_flux2_vae(monkeypatch: pytest.MonkeyPatch) -> None:
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    monkeypatch.setattr(Flux2VAE, "__init__", _refuse_real_model)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_the_real_model_guard_covers_the_weight_seams_of_the_vae_only_reference(
    index: int,
) -> None:
    """Positive control: a real WeightLoader / WeightApplier / PathResolution call fails
    instead of resolving or loading."""
    cls, name = _real_weight_loaders()[index]
    assert cls.__dict__[name].__func__ is _refuse_real_model, f"{name} unguarded"

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        getattr(cls, name)()


def test_the_real_model_guard_covers_the_real_flux2_vae_constructor() -> None:
    """Positive control: building the real Flux2VAE in a test fails on the spot."""
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        Flux2VAE()


@pytest.mark.parametrize("name", ["Flux1", "Flux2Klein", "Flux3Klein", "ZImage"])
def test_the_real_model_guard_covers_every_mflux_constructor_a_prep_can_reach(name: str) -> None:
    """Positive control; the identity check runs first, so an unguarded class is never built."""
    cls = _real_mflux_model_classes()[name]
    assert cls.__init__ is _refuse_real_model, f"{name} is not guarded"

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        cls(quantize=None, model_config=None)


@pytest.mark.parametrize("name", ["TAEF1", "TAEF2", "ZImage"])
def test_the_real_model_guard_covers_every_taef_download_a_prep_can_reach(name: str) -> None:
    """Positive control; the identity check runs first, so an unguarded class never downloads."""
    cls = _taef_classes()[name]
    assert cls.__dict__["from_pretrained"].__func__ is _refuse_real_model, f"{name} unguarded"

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        cls.from_pretrained(include_encoder=False)


def test_the_real_model_guard_fires_on_a_real_flux2_constructor() -> None:
    """Positive control: the FLUX.2 reference prep is never patched in this file's FLUX 3 tests,
    so a routing mistake to it must fail instead of loading Klein."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    with pytest.raises(AssertionError, match="real mflux model constructor"):
        bench._prep_full_vae_flux2(mx.zeros((1, 6, 128)), 32, 48)


def _parameters_of(dtypes: tuple[str, ...]) -> dict[str, object]:
    """A nested parameter tree, as `nn.Module.parameters()` returns it, with one array per dtype
    and the first dtype twice."""
    import mlx.core as mx

    arrays = [mx.zeros((1,), dtype=getattr(mx, name)) for name in (*dtypes, dtypes[0])]
    return {"decoder": {"blocks": [{"weight": a} for a in arrays]}}


class _FakeFlux3Reference:
    """Stands in for mflux's Flux3Klein in the full-VAE reference: records its build and the
    tensor its VAE was asked to decode, and returns a mid-grey (B, 3, H, W) image in [-1, 1]."""

    built: ClassVar[list[dict[str, object]]] = []
    decoded: ClassVar[list[object]] = []
    # None: the VAE has no `decode_mode` attribute at all (older mflux).
    vae_decode_mode: ClassVar[str | None] = None
    # The dtypes of the VAE's parameters, by MLX name.
    vae_dtypes: ClassVar[tuple[str, ...]] = ("bfloat16",)

    def __init__(self, *, quantize: int | None = None, model_config: object = None) -> None:
        import mlx.core as mx

        type(self).built.append({"quantize": quantize, "model_config": model_config})

        def _decode_packed_latents(packed: mx.array) -> mx.array:
            type(self).decoded.append(packed)
            batch, _, h, w = packed.shape
            return mx.zeros((batch, 3, h * 16, w * 16))

        vae_attrs: dict[str, object] = {
            "decode_packed_latents": staticmethod(_decode_packed_latents),
            "parameters": staticmethod(lambda: _parameters_of(type(self).vae_dtypes)),
        }
        if type(self).vae_decode_mode is not None:
            vae_attrs["decode_mode"] = type(self).vae_decode_mode
        self.vae = type("_Vae", (), vae_attrs)


@pytest.fixture
def fake_reference(monkeypatch: pytest.MonkeyPatch) -> type[_FakeFlux3Reference]:
    """The fake Klein model, standing in for both mflux's Flux2Klein and Flux3Klein."""
    import mflux.models.flux2.variants.txt2img.flux2_klein as flux2_module
    import mflux.models.flux3.variants.txt2img.flux3_klein as flux3_module

    monkeypatch.setattr(_FakeFlux3Reference, "built", [])
    monkeypatch.setattr(_FakeFlux3Reference, "decoded", [])
    monkeypatch.setattr(_FakeFlux3Reference, "vae_decode_mode", None)
    monkeypatch.setattr(_FakeFlux3Reference, "vae_dtypes", ("bfloat16",))
    monkeypatch.setattr(flux2_module, "Flux2Klein", _FakeFlux3Reference)
    monkeypatch.setattr(flux3_module, "Flux3Klein", _FakeFlux3Reference)
    return _FakeFlux3Reference


def test_prep_full_vae_flux2_builds_at_4_bits_by_default_and_says_so(fake_reference) -> None:
    """Catches: the FLUX.2 reference default moving away from the 4 bits the committed fixture
    was scored with, and a thunk that does not say how its reference was built."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    fake_reference.vae_decode_mode = "mode-from-the-vae"
    thunk = bench._prep_full_vae_flux2(mx.zeros((1, 6, 128)), 32, 48)

    assert [b["quantize"] for b in fake_reference.built] == [4]
    assert thunk.reference_info == {  # type: ignore[attr-defined]
        "family": "flux2-klein",
        "quantize": 4,
        "decode_mode": "mode-from-the-vae",
        "source": "full-model",
        "weight_dtypes": ["bfloat16"],
    }
    assert thunk().shape == (1, 32, 48, 3)


@pytest.mark.parametrize("bits", [4, 8])
def test_prep_full_vae_flux2_quantized_reference_never_takes_the_vae_only_path(
    fake_reference, bits: int
) -> None:
    """Catches: the VAE-only branch taken for a quantized reference (`if not quantize` would send
    nothing there, `quantize != 4` would send 8 bits there); the weight-seam guard fires if so."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    thunk = bench._prep_full_vae_flux2(mx.zeros((1, 6, 128)), 32, 48, quantize=bits)

    assert [b["quantize"] for b in fake_reference.built] == [bits]
    assert thunk.reference_info["source"] == "full-model"  # type: ignore[attr-defined]


# The bytes the fake snapshot's VAE file holds, and their sha256 (`hashlib.sha256`).
_FAKE_VAE_BYTES = b"not a real VAE, only bytes to hash"
_FAKE_VAE_SHA256 = hashlib.sha256(_FAKE_VAE_BYTES).hexdigest()
# mflux 0.24.0 `ModelRevisions.PINNED["black-forest-labs/FLUX.2-klein-4B"]`.
_KLEIN_4B_PIN = "e7b7dc27f91deacad38e78976d1f2b499d76a294"


class _FakeVaeOnly:
    """Stands in for mflux's WeightLoader.load_single_local,
    WeightApplier.apply_and_quantize_single and Flux2VAE; every call lands in one shared,
    ordered event log. `cache` is the tmp Hugging Face cache, `root` klein-4B's pinned snapshot
    in it."""

    events: ClassVar[list[tuple[object, ...]]] = []
    decoded: ClassVar[list[object]] = []
    loaded_weights: ClassVar[object] = object()
    cache: ClassVar[Path] = Path()
    root: ClassVar[Path] = Path()
    vae_dtypes: ClassVar[tuple[str, ...]] = ("bfloat16",)

    class Vae:
        decode_mode = "legacy"  # the real Flux2VAE's class default

        def __init__(self) -> None:
            _FakeVaeOnly.events.append(("Flux2VAE",))

        def parameters(self) -> dict[str, object]:
            _FakeVaeOnly.events.append(("parameters", self.decode_mode))
            return _parameters_of(_FakeVaeOnly.vae_dtypes)

        def decode_packed_latents(self, packed: object) -> object:
            import mlx.core as mx

            _FakeVaeOnly.decoded.append(packed)
            batch, _, h, w = packed.shape  # type: ignore[attr-defined]
            return mx.zeros((batch, 3, h * 16, w * 16))

    @staticmethod
    def load_single_local(component: Any, root_path: Path) -> object:
        _FakeVaeOnly.events.append(("load_single_local", component.name, root_path))
        return _FakeVaeOnly.loaded_weights

    @staticmethod
    def apply_and_quantize_single(
        weights: object,
        model: Any,
        component: Any,
        quantize_arg: int | None,
        quantization_predicate: object = None,
    ) -> None:
        _FakeVaeOnly.events.append(
            (
                "apply",
                weights is _FakeVaeOnly.loaded_weights,
                type(model).__name__,
                model.decode_mode,
                component.name,
                quantize_arg,
            )
        )


# mflux 0.24.0 `ModelRevisions.PINNED` for the two FLUX 3 Image Klein checkpoints.
_FLUX3_KLEIN_PIN = "8454017f9ebaada30c998fccd9f67a80c7580f68"
_FLUX3_KLEIN_BASE_PIN = "1469d27cfb9bb1bd81d3a93f5a023b39dbf136e4"
_FLUX3_CASES = [
    ("flux3-image-klein", "black-forest-labs/flux-3-image-klein", _FLUX3_KLEIN_PIN),
    ("flux3-image-klein-base", "black-forest-labs/flux-3-image-klein-base", _FLUX3_KLEIN_BASE_PIN),
]
_VAE_ONLY_CASES = [
    ("flux2-klein", "black-forest-labs/FLUX.2-klein-4B", _KLEIN_4B_PIN),
    *_FLUX3_CASES,
]


def _hf_cache_snapshot(cache: Path, repo_id: str, revision: str) -> Path:
    return cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision


@pytest.fixture
def vae_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A tmp Hugging Face cache (`HF_HUB_CACHE`) holding each VAE-only repo at mflux's pinned
    commit: one VAE file, its config, and a macOS `._` sidecar mflux skips."""
    import huggingface_hub.constants as hf_constants

    cache = tmp_path / "hf-cache"
    for _, repo_id, pin in _VAE_ONLY_CASES:
        vae_dir = _hf_cache_snapshot(cache, repo_id, pin) / "vae"
        vae_dir.mkdir(parents=True)
        (vae_dir / "diffusion_pytorch_model.safetensors").write_bytes(_FAKE_VAE_BYTES)
        (vae_dir / "._diffusion_pytorch_model.safetensors").write_bytes(b"AppleDouble")
        (vae_dir / "config.json").write_bytes(b"{}")
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    return cache


@pytest.fixture
def fake_vae_only(monkeypatch: pytest.MonkeyPatch, vae_cache: Path) -> type[_FakeVaeOnly]:
    """The three mflux seams of the VAE-only load, patched in their own modules, over
    `vae_cache`. Flux2Klein, `WeightLoader.load_single` and `PathResolution.resolve` stay under
    the autouse guard."""
    import mflux.models.flux2.model.flux2_vae.vae as vae_module
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader

    monkeypatch.setattr(_FakeVaeOnly, "events", [])
    monkeypatch.setattr(_FakeVaeOnly, "decoded", [])
    monkeypatch.setattr(_FakeVaeOnly, "vae_dtypes", ("bfloat16",))
    monkeypatch.setattr(_FakeVaeOnly, "cache", vae_cache)
    monkeypatch.setattr(
        _FakeVaeOnly,
        "root",
        _hf_cache_snapshot(vae_cache, "black-forest-labs/FLUX.2-klein-4B", _KLEIN_4B_PIN),
    )
    monkeypatch.setattr(
        WeightLoader, "load_single_local", staticmethod(_FakeVaeOnly.load_single_local)
    )
    monkeypatch.setattr(
        WeightApplier,
        "apply_and_quantize_single",
        staticmethod(_FakeVaeOnly.apply_and_quantize_single),
    )
    monkeypatch.setattr(vae_module, "Flux2VAE", _FakeVaeOnly.Vae)
    return _FakeVaeOnly


def test_prep_full_vae_flux2_bf16_loads_only_the_klein_4b_vae_file(fake_vae_only) -> None:
    """Catches: a bf16 reference that builds Flux2Klein (transformer + text encoder download;
    the autouse constructor guard fires), the wrong repo or file pattern, weights loaded from a
    folder other than the pinned snapshot, a quantized VAE, a missing low-memory decode mode,
    weights loaded but never applied, or a record that does not say the reference came from
    the VAE file alone, at which revision, with which file bytes."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    thunk = bench._prep_full_vae_flux2(mx.zeros((1, 6, 128)), 32, 48, quantize=None)

    assert fake_vae_only.events == [
        ("load_single_local", "vae", fake_vae_only.root),
        ("Flux2VAE",),
        ("apply", True, "Vae", "low_memory", "vae", None),
        ("parameters", "low_memory"),  # evaluated
        ("parameters", "low_memory"),  # read for the record
    ]
    assert thunk.reference_info == {  # type: ignore[attr-defined]
        "family": "flux2-klein",
        "quantize": None,
        "decode_mode": "low_memory",
        "source": "vae-only",
        "weight_dtypes": ["bfloat16"],
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
        "file_pattern": "vae/*.safetensors",
        "revision": _KLEIN_4B_PIN,
        "revision_pinned": _KLEIN_4B_PIN,
        "vae_files_sha256": {"vae/diffusion_pytorch_model.safetensors": _FAKE_VAE_SHA256},
    }
    assert thunk().shape == (1, 32, 48, 3)


def test_prep_full_vae_flux2_bf16_decodes_the_same_packed_layout_as_4_bit(
    fake_vae_only, fake_reference
) -> None:
    """Catches: the VAE-only path packing the tokens differently (transposed H/W, a missing NCHW
    transpose) from the 4-bit reference the committed history was scored with."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    latent = mx.arange(6 * 128, dtype=mx.float32).reshape(1, 6, 128)
    bench._prep_full_vae_flux2(latent, 32, 48, quantize=None)()
    bench._prep_full_vae_flux2(latent, 32, 48, quantize=4)()

    (vae_only_packed,) = fake_vae_only.decoded
    (full_model_packed,) = fake_reference.decoded
    assert vae_only_packed.shape == (1, 128, 2, 3)  # type: ignore[attr-defined]
    assert mx.array_equal(vae_only_packed, full_model_packed).item()  # type: ignore[arg-type]
    # token (row 1, col 2) = index 5, channel 7, lands at packed[0, 7, 1, 2]
    assert vae_only_packed[0, 7, 1, 2].item() == 5 * 128 + 7  # type: ignore[index]


@pytest.mark.parametrize(
    ("family", "quantize", "decode_mode"),
    [("flux3-image-klein", None, "mode-a"), ("flux3-image-klein-base", 8, None)],
)
def test_prep_full_vae_flux3_records_family_precision_and_decode_mode(
    fake_reference, family: str, quantize: int | None, decode_mode: str | None
) -> None:
    """Catches: a FLUX 3 reference record missing the precision or the VAE decode mode it ran
    with (strip decode vs full image), or naming the wrong family."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    fake_reference.vae_decode_mode = decode_mode
    thunk = bench._prep_full_vae_flux3(
        mx.zeros((1, 6, 128)), 32, 48, family=family, quantize=quantize
    )

    assert thunk.reference_info == {  # type: ignore[attr-defined]
        "family": family,
        "quantize": quantize,
        "decode_mode": decode_mode,
        "source": "full-model",
        "weight_dtypes": ["bfloat16"],
    }


def test_decoded_to_uint8_truncates_like_the_published_records_and_taef() -> None:
    """Catches: the full-VAE [-1, 1] -> uint8 conversion changing from the bd8f065 behaviour
    every published figure was produced with (scale in the decoder's dtype, truncating cast),
    e.g. a switch to rounding, which lifts mid-grey 127.5 to 128 on the reference side only.
    Oracle per value, by hand: -0.2109375 -> 0.39453125 * 255 = 100.6 -> 100;
    0.0 -> 127.5 -> 127; 1.0 -> 255; -1.0 -> 0; 2.0 clips to 255."""
    import mlx.core as mx
    import numpy as np
    import scripts.bench_decode as bench

    values = [[-0.2109375, 0.0, 1.0, -1.0, 2.0]]
    expected = np.broadcast_to(
        np.array([100, 127, 255, 0, 255], dtype=np.uint8)[None, None, :, None], (1, 1, 5, 3)
    )
    for dtype in (mx.bfloat16, mx.float32):
        decoded = mx.broadcast_to(mx.array(values, dtype=dtype)[None, None], (1, 3, 1, 5))
        image = bench._decoded_to_uint8_nhwc(decoded)
        assert image.dtype == mx.uint8
        assert image.shape == (1, 1, 5, 3)
        assert np.array_equal(np.array(image), expected), (dtype, np.array(image)[0, 0, :, 0])


def test_taef_decode_image_truncates_mid_grey_like_the_full_vae_reference() -> None:
    """Catches: TAEF's `decode_image` moving off truncation (127.5 -> 128) while the full-VAE
    reference it is scored against still truncates (127.5 -> 127), or the reverse."""
    from types import SimpleNamespace

    import mlx.core as mx
    import numpy as np
    import scripts.bench_decode as bench

    from mlx_taef.api import Taef

    stub = SimpleNamespace(decode=lambda latents: mx.full((1, 2, 2, 3), 0.5))
    taef_image = Taef.decode_image(stub, mx.zeros((1, 1, 1, 32)))  # type: ignore[arg-type]
    reference_image = bench._decoded_to_uint8_nhwc(mx.zeros((1, 3, 2, 2)))

    assert np.array_equal(np.array(taef_image), np.full((1, 2, 2, 3), 127, dtype=np.uint8))
    assert np.array_equal(np.array(reference_image), np.array(taef_image))


@pytest.mark.parametrize(
    ("family", "config_name", "quantize"),
    [
        ("flux3-image-klein", "flux3_image_klein", None),
        ("flux3-image-klein-base", "flux3_image_klein_base", 8),
    ],
)
def test_prep_full_vae_flux3_builds_the_family_config_and_decodes_mflux_unpacked_tokens(
    monkeypatch: pytest.MonkeyPatch, family: str, config_name: str, quantize: int | None
) -> None:
    """Catches: Base decoded by the distilled model (or the reverse), the reference built at a
    precision other than the capture's, and an h/w swap in the token unpack (non-square case:
    the oracle is mflux's own Flux3LatentCreator.unpack_latents, flux3_latent_creator.py:42-50)."""
    import mflux.models.flux3.variants.txt2img.flux3_klein as flux3_module
    import mlx.core as mx
    import numpy as np
    import scripts.bench_decode as bench
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    monkeypatch.setattr(_FakeFlux3Reference, "built", [])
    monkeypatch.setattr(_FakeFlux3Reference, "decoded", [])
    monkeypatch.setattr(flux3_module, "Flux3Klein", _FakeFlux3Reference)
    tokens = mx.arange(2 * 3 * 128).reshape(1, 6, 128).astype(mx.float32)

    image = bench._prep_full_vae_flux3(tokens, 32, 48, family=family, quantize=quantize)()

    assert _FakeFlux3Reference.built == [
        {"quantize": quantize, "model_config": getattr(ModelConfig, config_name)()}
    ]
    assert len(_FakeFlux3Reference.decoded) == 1
    expected = Flux3LatentCreator.unpack_latents(tokens, 32, 48)
    assert _FakeFlux3Reference.decoded[0].shape == (1, 128, 2, 3)
    assert np.array_equal(np.array(_FakeFlux3Reference.decoded[0]), np.array(expected))
    assert image.shape == (1, 32, 48, 3)
    assert image.dtype == mx.uint8
    # Mid-grey: 0 -> 127.5, truncated to 127 as TAEF's decode_image and the published records do.
    assert np.array_equal(np.array(image), np.full((1, 32, 48, 3), 127, dtype=np.uint8))


def test_prep_full_vae_flux3_refuses_an_unknown_family(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches: an unknown family string falling through to the distilled config (a Base latent
    with a typo in its family would be decoded by the wrong model and scored as if correct)."""
    import mflux.models.flux3.variants.txt2img.flux3_klein as flux3_module
    import mlx.core as mx
    import scripts.bench_decode as bench

    from mlx_taef.errors import TaefError

    monkeypatch.setattr(_FakeFlux3Reference, "built", [])
    monkeypatch.setattr(flux3_module, "Flux3Klein", _FakeFlux3Reference)

    with pytest.raises(TaefError, match="flux3-image-klein-bse"):
        bench._prep_full_vae_flux3(
            mx.zeros((1, 6, 128)), 32, 48, family="flux3-image-klein-bse", quantize=None
        )
    assert _FakeFlux3Reference.built == []


@pytest.fixture
def fake_flux3_vae_only(fake_vae_only, monkeypatch: pytest.MonkeyPatch) -> type[_FakeVaeOnly]:
    """The VAE-only seams of `fake_vae_only`, keeping each applied component as well."""
    from mflux.models.common.weights.loading.weight_applier import WeightApplier

    applied: list[object] = []
    monkeypatch.setattr(_FakeVaeOnly, "applied_components", applied, raising=False)

    def _apply(weights, model, component, quantize_arg, quantization_predicate=None):  # type: ignore[no-untyped-def]
        applied.append(component)
        return _FakeVaeOnly.apply_and_quantize_single(weights, model, component, quantize_arg)

    monkeypatch.setattr(WeightApplier, "apply_and_quantize_single", staticmethod(_apply))
    return fake_vae_only


@pytest.mark.parametrize(("family", "repo_id", "pin"), _FLUX3_CASES)
def test_prep_full_vae_flux3_vae_only_loads_only_the_family_vae_file(
    fake_flux3_vae_only, family: str, repo_id: str, pin: str
) -> None:
    """Catches: a VAE-only FLUX 3 reference that builds Flux3Klein (the autouse constructor guard
    fires), Base decoded with the distilled checkpoint's VAE (or the reverse), the wrong file
    pattern, weights loaded from a folder other than the pinned snapshot, a quantized VAE, a missing
    low-memory decode mode, weights never applied, or a record without the source, revision,
    pin and file hashes."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    thunk = bench._prep_full_vae_flux3(
        mx.zeros((1, 6, 128)), 32, 48, family=family, quantize=None, source="vae-only"
    )

    root = _hf_cache_snapshot(fake_flux3_vae_only.cache, repo_id, pin)
    assert fake_flux3_vae_only.events == [
        ("load_single_local", "vae", root),
        ("Flux2VAE",),
        ("apply", True, "Vae", "low_memory", "vae", None),
        ("parameters", "low_memory"),  # evaluated
        ("parameters", "low_memory"),  # read for the record
    ]
    assert thunk.reference_info == {  # type: ignore[attr-defined]
        "family": family,
        "quantize": None,
        "decode_mode": "low_memory",
        "source": "vae-only",
        "weight_dtypes": ["bfloat16"],
        "repo_id": repo_id,
        "file_pattern": "vae/*.safetensors",
        "revision": pin,
        "revision_pinned": pin,
        "vae_files_sha256": {"vae/diffusion_pytorch_model.safetensors": _FAKE_VAE_SHA256},
    }
    assert thunk().shape == (1, 32, 48, 3)


def _prep_vae_only(family: str) -> Any:
    """The bf16 VAE-only reference of `family`, built through its public prep."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    latent = mx.zeros((1, 6, 128))
    if family == "flux2-klein":
        return bench._prep_full_vae_flux2(latent, 32, 48, quantize=None)
    return bench._prep_full_vae_flux3(
        latent, 32, 48, family=family, quantize=None, source="vae-only"
    )


_VAE_FILE = "diffusion_pytorch_model.safetensors"
_VAE_INDEX = "diffusion_pytorch_model.safetensors.index.json"


def _no_snapshot(snapshot: Path) -> None:
    snapshot.rename(snapshot.parent.parent / "moved-away")


def _snapshot_at_another_commit(snapshot: Path) -> None:
    snapshot.rename(snapshot.parent / ("0" * 40))


def _only_a_sidecar(snapshot: Path) -> None:
    (snapshot / "vae" / _VAE_FILE).rename(snapshot / "elsewhere")


def _a_link_to_a_missing_blob(snapshot: Path) -> None:
    (snapshot / "vae" / _VAE_FILE).rename(snapshot / "elsewhere")
    (snapshot / "vae" / _VAE_FILE).symlink_to(snapshot / "blobs" / "gone")


def _one_shard_of_two_without_an_index(snapshot: Path) -> None:
    vae_dir = snapshot / "vae"
    (vae_dir / _VAE_FILE).rename(vae_dir / "model-00001-of-00002.safetensors")


def _an_index_naming_a_missing_shard(snapshot: Path) -> None:
    weight_map = {"a.weight": _VAE_FILE, "b.weight": "model-00002-of-00002.safetensors"}
    (snapshot / "vae" / _VAE_INDEX).write_text(json.dumps({"weight_map": weight_map}))


def _an_index_cut_short(snapshot: Path) -> None:
    (snapshot / "vae" / _VAE_INDEX).write_text('{"weight_map": {"a.weight"')


def _an_index_without_a_weight_map(snapshot: Path) -> None:
    (snapshot / "vae" / _VAE_INDEX).write_text('{"metadata": {"total_size": 1}}')


def _an_index_whose_weight_map_is_a_list(snapshot: Path) -> None:
    (snapshot / "vae" / _VAE_INDEX).write_text('{"weight_map": []}')


@pytest.mark.parametrize(
    "damage",
    [
        _no_snapshot,
        _snapshot_at_another_commit,
        _only_a_sidecar,
        _a_link_to_a_missing_blob,
        _one_shard_of_two_without_an_index,
        _an_index_naming_a_missing_shard,
        _an_index_cut_short,
        _an_index_without_a_weight_map,
        _an_index_whose_weight_map_is_a_list,
    ],
)
@pytest.mark.parametrize(("family", "repo_id", "pin"), _VAE_ONLY_CASES)
def test_vae_only_reference_refuses_an_incomplete_cache_with_the_download_command(
    fake_vae_only, family: str, repo_id: str, pin: str, damage: Any
) -> None:
    """Catches: an incomplete local VAE handed to mflux's resolver (whose last rule is a Hub
    download) or to its loader (a ValueError or FileNotFoundError), a snapshot at another commit
    taken for the pinned one, a `._` sidecar counted as the VAE file, an index never read; and a
    refusal that does not say exactly what to download."""
    from mlx_taef.errors import TaefError

    damage(_hf_cache_snapshot(fake_vae_only.cache, repo_id, pin))

    with pytest.raises(TaefError) as refusal:
        _prep_vae_only(family)

    assert f'hf download {repo_id} --revision {pin} --include "vae/*"' in str(refusal.value)
    assert fake_vae_only.events == []


@pytest.mark.parametrize(
    "damage", [_an_index_naming_a_missing_shard, _one_shard_of_two_without_an_index]
)
def test_vae_only_refusal_names_the_shard_that_is_missing(fake_vae_only, damage: Any) -> None:
    """Catches: a refusal that blames the whole VAE when one shard of it is missing."""
    from mlx_taef.errors import TaefError

    damage(fake_vae_only.root)

    with pytest.raises(TaefError, match=r"model-00002-of-00002\.safetensors"):
        _prep_vae_only("flux2-klein")


@pytest.mark.parametrize(("family", "repo_id", "pin"), _VAE_ONLY_CASES)
def test_vae_only_reference_accepts_a_complete_sharded_vae(
    fake_vae_only, family: str, repo_id: str, pin: str
) -> None:
    """Catches: any index refused, also one whose shards are all there."""
    vae_dir = _hf_cache_snapshot(fake_vae_only.cache, repo_id, pin) / "vae"
    (vae_dir / "model-00001-of-00002.safetensors").write_bytes(b"first shard")
    (vae_dir / "model-00002-of-00002.safetensors").write_bytes(b"second shard")
    _an_index_naming_a_missing_shard(vae_dir.parent)

    info = _prep_vae_only(family).reference_info

    assert info["vae_files_sha256"] == {
        f"vae/{_VAE_FILE}": _FAKE_VAE_SHA256,
        "vae/model-00001-of-00002.safetensors": hashlib.sha256(b"first shard").hexdigest(),
        "vae/model-00002-of-00002.safetensors": hashlib.sha256(b"second shard").hexdigest(),
    }


def test_vae_only_reference_accepts_a_complete_numbered_set_without_an_index(
    fake_vae_only,
) -> None:
    """Catches: a numbered set counted wrong (from 0, or one too many), so a complete sharded
    VAE is refused."""
    _one_shard_of_two_without_an_index(fake_vae_only.root)
    (fake_vae_only.root / "vae" / "model-00002-of-00002.safetensors").write_bytes(b"second shard")

    info = _prep_vae_only("flux2-klein").reference_info

    assert info["vae_files_sha256"] == {
        "vae/model-00001-of-00002.safetensors": _FAKE_VAE_SHA256,
        "vae/model-00002-of-00002.safetensors": hashlib.sha256(b"second shard").hexdigest(),
    }


def test_vae_only_reference_ignores_the_sidecar_of_an_index(fake_vae_only) -> None:
    """Catches: the macOS `._` file next to an index read as an index of its own, so a complete
    VAE copied from another disk is refused."""
    (fake_vae_only.root / "vae" / f"._{_VAE_INDEX}").write_bytes(b"\x00\x05\x16\x07\xff\xfe")

    info = _prep_vae_only("flux2-klein").reference_info

    assert info["vae_files_sha256"] == {f"vae/{_VAE_FILE}": _FAKE_VAE_SHA256}


@pytest.mark.parametrize(("family", "repo_id", "pin"), _VAE_ONLY_CASES)
def test_vae_only_reference_refuses_a_repo_mflux_does_not_pin(
    fake_vae_only, monkeypatch: pytest.MonkeyPatch, family: str, repo_id: str, pin: str
) -> None:
    """Catches: a repo without a pin loaded from whichever snapshot the cache holds."""
    from mflux.models.common.resolution.model_revisions import ModelRevisions

    from mlx_taef.errors import TaefError

    monkeypatch.delitem(ModelRevisions.PINNED, repo_id)

    with pytest.raises(TaefError, match=f"pins no revision for '{repo_id}'"):
        _prep_vae_only(family)
    assert fake_vae_only.events == []


@pytest.fixture(scope="session")
def real_load_single_local() -> Any:
    """The installed WeightLoader.load_single_local, taken before any function-scoped guard
    replaces it."""
    from mflux.models.common.weights.loading.weight_loader import WeightLoader

    return WeightLoader.__dict__["load_single_local"].__func__


def _save_tiny_vae(snapshot: Path, value: float) -> None:
    """One small bf16 tensor saved the way mflux saves a model, so mflux's real loader reads it
    without the full FLUX.2 key mapping."""
    import mlx.core as mx

    (snapshot / "vae").mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(snapshot / "vae" / _VAE_FILE),
        {"w": mx.full((2,), value, dtype=mx.bfloat16)},
        metadata={"mflux_version": "0.24.0", "quantization_level": "None"},
    )


@pytest.mark.parametrize(("family", "repo_id", "pin"), _VAE_ONLY_CASES)
def test_vae_only_reference_loads_the_pinned_snapshot_through_mflux_own_loader(
    real_load_single_local: Any,
    real_apply_and_quantize_single: Any,
    vae_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    family: str,
    repo_id: str,
    pin: str,
) -> None:
    """Catches: a same-named folder in the working directory, or a newer snapshot of the same
    repo, loaded instead of the pinned commit (mflux's resolver prefers the folder), and a record
    that names another revision than the one loaded. Loader and applier are mflux's own."""
    import mflux.models.flux2.model.flux2_vae.vae as vae_module
    import mlx.core as mx
    import mlx.nn as nn
    import scripts.bench_decode as bench
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader

    class _TinyVae(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = mx.zeros((2,))

    monkeypatch.setattr(WeightLoader, "load_single_local", staticmethod(real_load_single_local))
    monkeypatch.setattr(
        WeightApplier, "apply_and_quantize_single", staticmethod(real_apply_and_quantize_single)
    )
    monkeypatch.setattr(vae_module, "Flux2VAE", _TinyVae)
    pinned = _hf_cache_snapshot(vae_cache, repo_id, pin)
    _save_tiny_vae(pinned, 3.0)
    _save_tiny_vae(_hf_cache_snapshot(vae_cache, repo_id, "0" * 40), 5.0)
    _save_tiny_vae(tmp_path / "cwd" / repo_id, 7.0)
    monkeypatch.chdir(tmp_path / "cwd")

    if family == "flux2-klein":
        vae, facts = bench._load_flux2_vae_only()
    else:
        vae, facts = bench._load_flux3_vae_only(family)

    assert vae.w.tolist() == [3.0, 3.0]
    assert facts["revision"] == pin
    saved = (pinned / "vae" / _VAE_FILE).read_bytes()
    assert facts["vae_files_sha256"] == {f"vae/{_VAE_FILE}": hashlib.sha256(saved).hexdigest()}


@pytest.mark.parametrize("bits", [4, 8])
def test_flux3_vae_only_refuses_a_quantized_reference(fake_flux3_vae_only, bits: int) -> None:
    """Catches: a quantized VAE-only reference silently built at bf16 (or quantized after load),
    which would score a q4/q8 capture against a reference of another precision."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    from mlx_taef.errors import TaefError

    with pytest.raises(TaefError, match="vae-only"):
        bench._prep_full_vae_flux3(
            mx.zeros((1, 6, 128)),
            32,
            48,
            family="flux3-image-klein",
            quantize=bits,
            source="vae-only",
        )
    assert fake_flux3_vae_only.events == []


def test_prep_full_vae_flux3_refuses_an_unknown_source(fake_flux3_vae_only, fake_reference) -> None:
    """Catches: a misspelled source falling through to one of the two builds."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    from mlx_taef.errors import TaefError

    with pytest.raises(TaefError, match="vae_only"):
        bench._prep_full_vae_flux3(
            mx.zeros((1, 6, 128)),
            32,
            48,
            family="flux3-image-klein",
            quantize=None,
            source="vae_only",
        )
    assert fake_flux3_vae_only.events == []
    assert fake_reference.built == []


def test_flux3_vae_only_decodes_the_same_unpacked_tokens_as_the_full_model(
    fake_flux3_vae_only, fake_reference
) -> None:
    """Catches: the VAE-only path unpacking the tokens differently from the full-model reference
    (an h/w swap on a non-square latent; the oracle is mflux's own unpack_latents)."""
    import mlx.core as mx
    import numpy as np
    import scripts.bench_decode as bench
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    tokens = mx.arange(6 * 128, dtype=mx.float32).reshape(1, 6, 128)
    for source in ("vae-only", "full-model"):
        image = bench._prep_full_vae_flux3(
            tokens, 32, 48, family="flux3-image-klein", quantize=None, source=source
        )()
        assert np.array_equal(np.array(image), np.full((1, 32, 48, 3), 127, dtype=np.uint8))

    (vae_only,) = fake_flux3_vae_only.decoded
    (full_model,) = fake_reference.decoded
    expected = np.array(Flux3LatentCreator.unpack_latents(tokens, 32, 48))
    assert np.array_equal(np.array(vae_only), expected)
    assert np.array_equal(np.array(full_model), expected)


@pytest.mark.parametrize("family", ["flux3-image-klein", "flux3-image-klein-base"])
def test_flux3_vae_only_builds_the_vae_the_way_mflux_flux3_initializer_does(
    fake_flux3_vae_only, monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    """Catches any drift from what the installed mflux's Flux3Initializer does to its VAE: the
    class it builds, the decode mode it sets, the weight definition's `vae` component (mapping,
    precision, subdir) and the quantize argument it applies for a bf16 model. The initializer
    itself runs (its heavy transformer and text encoder replaced by stubs, its weight applier by a
    recorder), so a future mflux that changes any of these goes red here."""
    from types import SimpleNamespace

    import mflux.models.flux2.model.flux2_vae.vae as vae_module
    import mflux.models.flux3.flux3_initializer as init_module
    import scripts.bench_decode as bench
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.weights.loading.weight_applier import WeightApplier

    # The class the initializer builds is the one the loader names: the fixture has put its fake
    # over `vae_module.Flux2VAE`, the initializer's own import still holds the real class.
    real_vae_class = init_module.Flux2VAE
    assert (real_vae_class.__module__, real_vae_class.__name__) == (vae_module.__name__, "Flux2VAE")

    class _InitVae(_FakeVaeOnly.Vae):
        DECODE_LEGACY = real_vae_class.DECODE_LEGACY
        DECODE_LOW_MEMORY = real_vae_class.DECODE_LOW_MEMORY
        DECODE_FULL_PRECISION = real_vae_class.DECODE_FULL_PRECISION
        decode_mode = real_vae_class.decode_mode

    applied: list[dict[str, object]] = []

    def _record_apply(weights, models, quantize_arg, weight_definition):  # type: ignore[no-untyped-def]
        applied.append(
            {"models": models, "quantize": quantize_arg, "definition": weight_definition}
        )

    monkeypatch.setattr(init_module, "Flux2VAE", _InitVae)
    monkeypatch.setattr(init_module, "Flux3Transformer", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(init_module, "Qwen3TextEncoder", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(WeightApplier, "apply_and_quantize", staticmethod(_record_apply))
    config = getattr(ModelConfig, bench._FLUX3_MODEL_CONFIGS[family])()
    model = SimpleNamespace(model_config=config)
    init_module.Flux3Initializer._init_models(model)
    definition = init_module.Flux3Initializer.weight_definition(config)
    init_module.Flux3Initializer._apply_weights(model, object(), None, definition)
    monkeypatch.setattr(vae_module, "Flux2VAE", _InitVae)

    vae, _ = bench._load_flux3_vae_only(family)

    assert type(vae) is type(model.vae) is _InitVae
    assert vars(vae) == vars(model.vae)
    assert vae.decode_mode == model.vae.decode_mode
    (call,) = applied
    assert call["models"]["vae"] is model.vae  # type: ignore[index]
    assert call["quantize"] is None
    init_vae_component = next(c for c in definition.get_components() if c.name == "vae")
    (ours,) = fake_flux3_vae_only.applied_components
    assert ours == init_vae_component


@pytest.fixture(scope="session")
def real_apply_and_quantize_single() -> Any:
    """The installed WeightApplier.apply_and_quantize_single, taken before any function-scoped
    guard replaces it."""
    from mflux.models.common.weights.loading.weight_applier import WeightApplier

    return WeightApplier.__dict__["apply_and_quantize_single"].__func__


@pytest.mark.parametrize("family", ["flux3-image-klein", "flux3-image-klein-base"])
def test_single_component_apply_matches_the_initializer_apply_for_a_bf16_vae(
    real_apply_and_quantize_single: Any, family: str
) -> None:
    """Catches: `apply_and_quantize_single(..., None)` (the VAE-only path) and the initializer's
    `apply_and_quantize(..., quantize_arg=None)` diverging for the FLUX 3 VAE component (a
    weight_subkey only one honours, a quantization only one applies)."""
    import mlx.core as mx
    import mlx.nn as nn
    import scripts.bench_decode as bench
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.weights.loading.loaded_weights import LoadedWeights, MetaData
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.flux3.flux3_initializer import Flux3Initializer

    definition = Flux3Initializer.weight_definition(
        getattr(ModelConfig, bench._FLUX3_MODEL_CONFIGS[family])()
    )
    component = next(c for c in definition.get_components() if c.name == "vae")
    stored = {"proj": {"weight": mx.full((4, 64), 0.5, dtype=mx.bfloat16), "bias": mx.ones((4,))}}

    def _module() -> nn.Module:
        module = nn.Module()
        module.proj = nn.Linear(64, 4)
        return module

    via_initializer, via_single = _module(), _module()
    WeightApplier.apply_and_quantize(
        weights=LoadedWeights(components={"vae": stored}, meta_data=MetaData()),
        models={"vae": via_initializer},
        quantize_arg=None,
        weight_definition=definition,
    )
    real_apply_and_quantize_single(
        LoadedWeights(components={"vae": stored}, meta_data=MetaData()), via_single, component, None
    )

    assert type(via_single.proj) is type(via_initializer.proj) is nn.Linear
    assert via_single.proj.weight.dtype == via_initializer.proj.weight.dtype == mx.bfloat16
    assert mx.array_equal(via_single.proj.weight, via_initializer.proj.weight).item()
    assert mx.array_equal(via_single.proj.bias, via_initializer.proj.bias).item()


@pytest.mark.parametrize(("family", "repo_id", "pin"), _VAE_ONLY_CASES)
def test_vae_only_reference_records_the_dtypes_its_weights_really_have(
    fake_vae_only, family: str, repo_id: str, pin: str
) -> None:
    """Catches: a record that assumes bf16 because nothing was quantized, when the loaded VAE
    also holds float32 weights."""
    fake_vae_only.vae_dtypes = ("float32", "bfloat16")

    info = _prep_vae_only(family).reference_info

    assert info["weight_dtypes"] == ["bfloat16", "float32"]
    assert info["quantize"] is None


@pytest.mark.parametrize("family", ["flux2-klein", "flux3-image-klein", "flux3-image-klein-base"])
def test_full_model_reference_records_the_dtypes_its_weights_really_have(
    fake_reference, family: str
) -> None:
    """Catches: the dtypes recorded for the VAE-only reference alone, or only one dtype of a
    quantized VAE (packed uint32 weights next to bf16 scales)."""
    import mlx.core as mx
    import scripts.bench_decode as bench

    fake_reference.vae_dtypes = ("uint32", "bfloat16")
    latent = mx.zeros((1, 6, 128))
    if family == "flux2-klein":
        thunk = bench._prep_full_vae_flux2(latent, 32, 48, quantize=4)
    else:
        thunk = bench._prep_full_vae_flux3(latent, 32, 48, family=family, quantize=4)

    assert thunk.reference_info["weight_dtypes"] == ["bfloat16", "uint32"]
    assert thunk.reference_info["quantize"] == 4


def test_weight_dtypes_are_read_from_a_real_quantized_module() -> None:
    """Catches: a walk that stops at the top level of a real `nn.Module` tree, or MLX dtype names
    recorded with their module prefix (`mlx.core.bfloat16`)."""
    import mlx.core as mx
    import mlx.nn as nn
    import scripts.bench_decode as bench

    vae = nn.Module()
    vae.attention = nn.Linear(64, 64)
    vae.attention.set_dtype(mx.bfloat16)
    vae.mean = mx.zeros((4,), dtype=mx.float32)
    nn.quantize(vae, bits=4)

    info = bench._reference_info(vae, family="flux2-klein", quantize=4)

    assert info["weight_dtypes"] == ["bfloat16", "float32", "uint32"]
