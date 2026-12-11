"""Decision-logic tests for scripts/ab_taef2_bn_domain.py.

The model-loading workers are exercised by the real run; these tests pin the three places a
silent mistake would corrupt the A/B itself: the domain switch, the resume logic, and the verdict.
"""

import json
from pathlib import Path
from typing import ClassVar

import mlx.core as mx
import numpy as np
import pytest


def _packed_and_stats() -> tuple[mx.array, mx.array, mx.array]:
    lh, lw = 2, 3
    packed = mx.arange(lh * lw * 128).reshape(1, lh * lw, 128).astype(mx.float32) / 100.0
    bn_mean = mx.arange(128).astype(mx.float32) / 64.0
    bn_var = mx.full((128,), 3.0)
    return packed, bn_mean, bn_var


def test_identity_condition_ignores_the_bn_stats_and_inverse_applies_them() -> None:
    """Catches: both conditions decoding the same domain (an A/B that compares A with A)."""
    import scripts.ab_taef2_bn_domain as ab

    from mlx_taef.integrations.mflux import unpack_flux2_latent

    packed, bn_mean, bn_var = _packed_and_stats()
    kw = {"latent_height": 2, "latent_width": 3}
    identity = np.array(ab._unpack_for("identity", packed, 32, 48, bn_mean, bn_var))
    inverse = np.array(ab._unpack_for("bn_inverse", packed, 32, 48, bn_mean, bn_var))

    assert np.array_equal(identity, np.array(unpack_flux2_latent(packed, **kw)))
    assert np.array_equal(
        inverse, np.array(unpack_flux2_latent(packed, bn_mean=bn_mean, bn_var=bn_var, **kw))
    )
    assert not np.allclose(identity, inverse)


def test_pending_units_skips_ok_results_and_retries_failed_or_missing(tmp_path: Path) -> None:
    """Catches: a resume that re-runs finished units, or trusts a failed unit's file."""
    import scripts.ab_taef2_bn_domain as ab

    ok = {"status": "ok", "latent_sha256": "aaaa"}
    failed = {"status": "failed", "latent_sha256": "aaaa"}
    ab._unit_result_path(tmp_path, "lat", "vanilla_vae").write_text(json.dumps(ok))
    ab._unit_image_path(tmp_path, "lat", "vanilla_vae").write_bytes(b"png")
    ab._unit_result_path(tmp_path, "lat", "bn_inverse").write_text(json.dumps(failed))
    assert ab._pending_units(tmp_path, "lat", latent_sha256="aaaa", current={}) == [
        "bn_inverse",
        "identity",
    ]


def test_verdict_needs_both_metrics_to_agree_and_treats_lpips_as_lower_is_better() -> None:
    """Catches: reading LPIPS as higher-is-better, or crowning a winner on a split decision."""
    import scripts.ab_taef2_bn_domain as ab

    clear = ab._verdict(
        {"bn_inverse": {"ssim": 0.62, "lpips": 0.40}, "identity": {"ssim": 0.90, "lpips": 0.10}}
    )
    assert clear["winner"] == "identity"

    split = ab._verdict(
        {"bn_inverse": {"ssim": 0.62, "lpips": 0.10}, "identity": {"ssim": 0.90, "lpips": 0.40}}
    )
    assert split["winner"] == "inconclusive"

    close = ab._verdict(
        {"bn_inverse": {"ssim": 0.700, "lpips": 0.30}, "identity": {"ssim": 0.705, "lpips": 0.29}}
    )
    assert close["winner"] == "inconclusive"


def test_verdict_without_lpips_decides_on_ssim_margin_alone() -> None:
    """Catches: a missing LPIPS scorer (no torch) silently blocking any verdict."""
    import scripts.ab_taef2_bn_domain as ab

    out = ab._verdict(
        {"bn_inverse": {"ssim": 0.85, "lpips": None}, "identity": {"ssim": 0.60, "lpips": None}}
    )
    assert out["winner"] == "bn_inverse"


def test_pending_units_reruns_results_that_belong_to_a_different_latent(tmp_path: Path) -> None:
    """Catches: a second latent with the same file stem re-scoring the first latent's images."""
    import scripts.ab_taef2_bn_domain as ab

    for condition in ab.CONDITIONS:
        ab._unit_result_path(tmp_path, "lat", condition).write_text(
            json.dumps({"status": "ok", "latent_sha256": "aaaa"})
        )
        ab._unit_image_path(tmp_path, "lat", condition).write_bytes(b"png")
    assert ab._pending_units(tmp_path, "lat", latent_sha256="aaaa", current={}) == []
    assert ab._pending_units(tmp_path, "lat", latent_sha256="bbbb", current={}) == list(
        ab.CONDITIONS
    )


def test_install_worker_limits_maps_each_condition_to_its_wired_cap(monkeypatch) -> None:
    """Catches: the full-VAE arm (the heaviest decode) running under TAEF2's ~1-2 GB wired cap
    because the condition -> bench-condition mapping collapsed to "taef2"."""
    import scripts.ab_taef2_bn_domain as ab
    import scripts.bench_decode as bench

    caps: list[int] = []
    monkeypatch.setattr(bench, "_install_memory_caps", lambda cap: caps.append(cap) or cap)

    assert ab._install_worker_limits("vanilla_vae") == bench._resolve_cap_gb(
        condition="vanilla_vae"
    )
    for condition in ab._TAEF2_CONDITIONS:
        assert ab._install_worker_limits(condition) == bench._resolve_cap_gb(condition="taef2")
    assert caps[0] > caps[1] == caps[2]


def test_every_worker_hands_its_cache_bound_to_the_watchdog(monkeypatch, tmp_path) -> None:
    """Catches: a worker (the full-VAE arm is the heaviest) running with MLX's near-device-size
    default cache limit, or with the watchdog's generic bound instead of the condition's own
    (6 GiB for the full VAE, 2 GiB for the TAEF2 arms). The watchdog installs the bound, so
    the worker must pass it; a second bare `mx.set_cache_limit` call would be overridden."""
    import argparse

    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs

    class _StopError(Exception):
        pass

    class _FakeWatchdog:
        def stop(self) -> None:
            pass

    install_calls: list[dict[str, object]] = []

    def _fake_install(result_path, scenario: str, **kwargs: object) -> _FakeWatchdog:
        install_calls.append(kwargs)
        return _FakeWatchdog()

    monkeypatch.setattr(rs, "_install_live_watchdog", _fake_install)
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(mx, "load", lambda path: (_ for _ in ()).throw(_StopError()))

    for condition in ab.CONDITIONS:
        install_calls.clear()
        args = argparse.Namespace(
            worker=condition, latent=tmp_path / "lat.safetensors", out_dir=tmp_path
        )
        with pytest.raises(_StopError):
            ab._worker_main(args)
        assert install_calls[0]["cache_limit_bytes"] == ab._cache_limit_bytes(condition)
        assert 0 < ab._cache_limit_bytes(condition) <= 8 * 1024**3


def test_unit_result_records_the_watchdog_policy_and_observed_peak(monkeypatch, tmp_path) -> None:
    """Catches: an A/B unit result that states the wired cap it ran under but not the cache
    bound or the observed active+cache peak, so the report cannot say how close it came."""
    import argparse

    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {"cache_limit_bytes": 2 * 1024**3, "interval_s": 0.05}
        observed: ClassVar[dict[str, object]] = {
            "peak_total_memory_bytes": 5,
            "peak_cache_memory_bytes": 3,
        }

        def stop(self) -> None:
            pass

    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(
        "scripts.bench_decode._prep_full_vae_flux2",
        lambda latent, h, w, *, quantize=4: _thunk_with_info(
            {"family": "flux2-klein", "quantize": quantize, "decode_mode": _FAKE_DECODE_MODE}
        ),
    )
    monkeypatch.setattr(ab, "_save_png", lambda image, target: target.write_bytes(b"png"))
    latent = tmp_path / "lat.safetensors"
    mx.save_safetensors(
        str(latent), {"latent": mx.zeros((1, 4, 16)), "height": mx.array(16), "width": mx.array(16)}
    )
    args = argparse.Namespace(
        worker="vanilla_vae",
        latent=latent,
        out_dir=tmp_path,
        reference_quantize=None,
        flux3_reference=None,
    )

    assert ab._worker_main(args) == 0
    result = json.loads(ab._unit_result_path(tmp_path, "lat", "vanilla_vae").read_text())
    assert result["watchdog"] == _FakeWatchdog.policy
    assert result["watchdog_observed"] == _FakeWatchdog.observed


def test_score_keeps_a_computed_lpips_when_the_other_arm_fails(tmp_path: Path, monkeypatch) -> None:
    """Catches: one arm's scoring error silently discarding the other arm's valid LPIPS."""
    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs
    from PIL import Image

    rng = np.random.default_rng(0)
    for condition in ab.CONDITIONS:
        pixels = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(ab._unit_image_path(tmp_path, "lat", condition))

    def _fake_scorer(ref: Path, cand: Path) -> float:
        if "identity" in cand.name:
            raise RuntimeError("scorer fell over")
        return 0.25

    monkeypatch.setattr(rs, "_build_lpips_score_fn", lambda: _fake_scorer)

    out = ab._score(tmp_path, "lat", with_lpips=True)

    assert out["scores"]["bn_inverse"]["lpips"] == 0.25
    assert out["scores"]["identity"]["lpips"] is None
    assert "identity" in out["lpips_note"]


def test_pending_units_treats_a_truncated_result_file_as_pending(tmp_path: Path) -> None:
    """Catches: a worker killed mid-write crashing the orchestrator's resume with a JSON error."""
    import scripts.ab_taef2_bn_domain as ab

    ab._unit_result_path(tmp_path, "lat", "vanilla_vae").write_text('{"status": "o')
    assert ab._pending_units(tmp_path, "lat", latent_sha256="aaaa", current={}) == list(
        ab.CONDITIONS
    )


def _fake_worker_factory(fail_on: str | None):
    """A stand-in for the model-loading worker subprocess: writes a tiny PNG + an ok result."""
    import subprocess

    import scripts.ab_taef2_bn_domain as ab
    from PIL import Image

    def _run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        condition = cmd[cmd.index("--worker") + 1]
        latent = Path(cmd[cmd.index("--latent") + 1])
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        if condition == fail_on:
            return subprocess.CompletedProcess(cmd, 70)
        out_dir.mkdir(parents=True, exist_ok=True)
        shade = {"vanilla_vae": 120, "bn_inverse": 60, "identity": 118}[condition]
        Image.new("RGB", (16, 16), (shade, shade, shade)).save(
            ab._unit_image_path(out_dir, latent.stem, condition)
        )
        ab._unit_result_path(out_dir, latent.stem, condition).write_text(
            json.dumps(
                {
                    "status": "ok",
                    "condition": condition,
                    "latent_sha256": ab._sha256(latent),
                    "environment": ab._environment(),
                }
            )
        )
        return subprocess.CompletedProcess(cmd, 0)

    return _run


def _orchestrate(tmp_path: Path, monkeypatch, latent_bytes: bytes, fail_on: str | None) -> int:
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(latent_bytes)
    monkeypatch.setattr(ab.subprocess, "run", _fake_worker_factory(fail_on))
    monkeypatch.setattr(ab, "_environment", dict)
    return ab.main(["--latent", str(latent), "--out-dir", str(tmp_path / "out"), "--no-lpips"])


def test_a_failed_rerun_on_a_new_latent_leaves_the_published_results_consistent(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: re-running into a directory that holds another latent's results, failing midway,
    and leaving the old report next to images decoded from the new latent."""
    import scripts.ab_taef2_bn_domain as ab

    out = tmp_path / "out"
    assert _orchestrate(tmp_path, monkeypatch, b"first latent", fail_on=None) == 0
    published = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert "lat.report.json" in published

    assert _orchestrate(tmp_path, monkeypatch, b"second latent", fail_on="identity") == 1

    assert {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()} == published

    # The retry resumes from the staged units instead of redoing them, then publishes as a whole.
    ran: list[str] = []
    real = _fake_worker_factory(None)
    monkeypatch.setattr(
        ab.subprocess,
        "run",
        lambda cmd, **kw: ran.append(cmd[cmd.index("--worker") + 1]) or real(cmd),
    )
    latent = tmp_path / "lat.safetensors"
    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 0
    assert ran == ["identity"]
    report = json.loads((out / "lat.report.json").read_text())
    assert report["latent_sha256"] == ab._sha256(latent)
    assert {u["latent_sha256"] for u in report["units"].values()} == {ab._sha256(latent)}
    assert [p for p in out.iterdir() if p.is_dir()] == []


def test_a_complete_run_is_not_repeated(tmp_path: Path, monkeypatch) -> None:
    """Catches: the resume check ignoring published results and reloading three models."""
    import scripts.ab_taef2_bn_domain as ab

    assert _orchestrate(tmp_path, monkeypatch, b"same latent", fail_on=None) == 0
    ran: list[str] = []
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **kw: ran.append("x"))
    latent = tmp_path / "lat.safetensors"
    assert ab.main(["--latent", str(latent), "--out-dir", str(tmp_path / "out"), "--no-lpips"]) == 0
    assert ran == []


def test_the_orchestrator_stops_at_the_first_failed_unit(tmp_path: Path, monkeypatch) -> None:
    """Catches: carrying on after a failed worker, loading every remaining model and assembling
    a report from a run that did not complete."""
    import scripts.ab_taef2_bn_domain as ab

    launched: list[str] = []
    fake = _fake_worker_factory("bn_inverse")

    def _recording(cmd: list[str], **kwargs: object):
        launched.append(cmd[cmd.index("--worker") + 1])
        return fake(cmd)

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    monkeypatch.setattr(ab.subprocess, "run", _recording)
    monkeypatch.setattr(ab, "_environment", dict)
    out = tmp_path / "out"

    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 1

    assert launched == ["vanilla_vae", "bn_inverse"]
    assert list(out.glob("*.report.json")) == []
    staged = json.loads(
        ab._unit_result_path(
            ab._staging_dir(out, ab._sha256(latent)), "lat", "bn_inverse"
        ).read_text()
    )
    assert staged["status"] == "failed"


def test_image_stats_report_candidate_minus_reference(tmp_path: Path) -> None:
    """Catches: a flipped sign, which would describe a darker decode as a brighter one."""
    import scripts.ab_taef2_bn_domain as ab
    from PIL import Image

    ref, cand = tmp_path / "ref.png", tmp_path / "cand.png"
    Image.new("RGB", (8, 8), (100, 100, 100)).save(ref)
    Image.new("RGB", (8, 8), (110, 90, 100)).save(cand)

    stats = ab._image_stats(ref, cand)

    assert stats["mean_rgb_shift_255"] == [10.0, -10.0, 0.0]
    assert stats["mae_255"] == pytest.approx(20 / 3, abs=1e-3)


@pytest.mark.parametrize("moves_before_interrupt", [1, 2, 3, 4, 5, 6])
def test_an_interrupted_publish_is_never_mistaken_for_a_complete_result(
    tmp_path: Path, monkeypatch, moves_before_interrupt: int
) -> None:
    """Catches: Ctrl-C between two file moves leaving `--out-dir` looking complete (every later
    run says "already measured") while an image or the report is still stuck in staging."""
    import scripts.ab_taef2_bn_domain as ab

    real_replace = Path.replace
    moved = {"n": 0}

    def _interrupting_replace(self: Path, target: Path) -> Path:
        if moved["n"] >= moves_before_interrupt:
            raise KeyboardInterrupt
        moved["n"] += 1
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", _interrupting_replace)
    with pytest.raises(KeyboardInterrupt):
        _orchestrate(tmp_path, monkeypatch, b"a latent", fail_on=None)
    monkeypatch.setattr(Path, "replace", real_replace)

    out, latent = tmp_path / "out", tmp_path / "lat.safetensors"
    assert not ab._is_published(out, "lat", ab._sha256(latent), current={})

    # The next run finishes the job without loading a single model again.
    launched: list[str] = []
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **kw: launched.append("x"))
    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 0
    assert launched == []
    assert ab._is_published(out, "lat", ab._sha256(latent), current={})
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f"lat.{c}.{ext}" for c in ab.CONDITIONS for ext in ("json", "png")] + ["lat.report.json"]
    )


def test_a_result_with_a_missing_image_is_measured_again(tmp_path: Path, monkeypatch) -> None:
    """Catches: trusting a unit's JSON while the image it describes is gone."""
    import scripts.ab_taef2_bn_domain as ab

    assert _orchestrate(tmp_path, monkeypatch, b"a latent", fail_on=None) == 0
    out, latent = tmp_path / "out", tmp_path / "lat.safetensors"
    ab._unit_image_path(out, "lat", "vanilla_vae").unlink()

    launched: list[str] = []
    fake = _fake_worker_factory(None)
    monkeypatch.setattr(
        ab.subprocess,
        "run",
        lambda cmd, **kw: launched.append(cmd[cmd.index("--worker") + 1]) or fake(cmd),
    )
    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 0
    assert launched == ["vanilla_vae"]
    assert ab._unit_image_path(out, "lat", "vanilla_vae").exists()


# ---------------------------------------------------------------------------
# FLUX 3 Image Klein: family routing, several latents per run, complete record
# ---------------------------------------------------------------------------

_COMMITTED_FLUX2_FIXTURE = (
    Path(__file__).parent / "fixtures" / "showcase_latents" / "flux2_klein_base_4b.safetensors"
)


def _refuse(*args: object, **kwargs: object) -> None:
    raise AssertionError("a test reached a real model constructor")


def _guarded_entry_points() -> list[tuple[object, str]]:
    """Every model constructor the A/B worker or the capture `main` can reach, and the Hub
    download functions mflux binds by name (`from huggingface_hub import snapshot_download`)."""
    import mflux.models.common.resolution.path_resolution as path_resolution
    import mflux.models.common.tokenizer.tokenizer_loader as tokenizer_loader
    from mflux.models.flux.variants.txt2img.flux import Flux1
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
    from mflux.models.krea2.variants.txt2img.krea2 import Krea2
    from mflux.models.z_image.variants.z_image import ZImage as MfluxZImage

    import mlx_taef.download as taef_download

    return [
        (Flux1, "__init__"),
        (Flux2Klein, "__init__"),
        (Flux3Klein, "__init__"),
        (Krea2, "__init__"),
        (MfluxZImage, "__init__"),
        (path_resolution, "snapshot_download"),
        (tokenizer_loader, "snapshot_download"),
        (taef_download, "get_or_convert"),
    ]


@pytest.fixture(autouse=True)
def _refuse_real_models(monkeypatch) -> None:
    """Any test here that reaches a real model constructor, an mflux Hub download or a TAEF2
    weight fetch fails. `HF_HUB_OFFLINE` is not set here: huggingface_hub reads it once at
    import, so only the command line (`HF_HUB_OFFLINE=1 uv run pytest ...`) makes it effective.
    """
    from mlx_taef.api import TAEF2

    for owner, name in _guarded_entry_points():
        monkeypatch.setattr(owner, name, _refuse)
    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_refuse))


def test_the_real_model_guard_fires_on_a_real_taef2_load() -> None:
    """Positive control: a TAEF2 arm that reached the real loader would download weights."""
    from mlx_taef.api import TAEF2

    with pytest.raises(AssertionError, match="real model constructor"):
        TAEF2.from_pretrained(include_encoder=False)


def test_the_autouse_guard_patches_every_listed_constructor_and_hub_download() -> None:
    """Catches: a misrouted worker or capture (Flux1, Krea 2, mflux Z-Image) reaching a real
    constructor that loads or downloads weights. Checked by identity: calling an unguarded
    constructor here would itself start the download the guard exists to stop."""
    names = [f"{getattr(o, '__name__', o)}.{n}" for o, n in _guarded_entry_points()]
    unguarded = [
        label
        for label, (owner, name) in zip(names, _guarded_entry_points(), strict=True)
        if getattr(owner, name) is not _refuse
    ]
    assert len(names) == 8
    assert unguarded == []


_FAKE_DECODE_MODE = "fake-decode-mode"


def _thunk_with_info(info: dict[str, object]):
    """A decode thunk honouring the prep contract: it carries `reference_info`."""

    def _decode():
        return mx.zeros((1, 2, 2, 3), dtype=mx.uint8)

    _decode.reference_info = info  # type: ignore[attr-defined]
    return _decode


class _ReferenceRecorder:
    """Replaces both full-VAE preps: records which one the worker picked and with what.

    The thunks report a `decode_mode` the worker cannot know, so a record rebuilt by the worker
    instead of taken from the prep shows up."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.flux3_sources: list[str] = []

    def flux2(self, latent, height, width, *, quantize=4):
        self.calls.append(("flux2", {"height": height, "width": width, "quantize": quantize}))
        return _thunk_with_info(
            {"family": "flux2-klein", "quantize": quantize, "decode_mode": _FAKE_DECODE_MODE}
        )

    def flux3(self, latent, height, width, *, family, quantize, source="full-model"):
        self.calls.append(("flux3", {"family": family, "quantize": quantize}))
        self.flux3_sources.append(source)
        return _thunk_with_info(
            {"family": family, "quantize": quantize, "decode_mode": _FAKE_DECODE_MODE}
        )


def _run_reference_worker(
    monkeypatch,
    tmp_path: Path,
    latent: Path,
    reference_quantize: str | None = None,
    flux3_reference: str | None = None,
) -> _ReferenceRecorder:
    import argparse

    import scripts.ab_taef2_bn_domain as ab
    import scripts.bench_decode as bench
    import scripts.run_showcase as rs

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    recorder = _ReferenceRecorder()
    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(ab, "_environment", lambda: {"fake": "environment"})
    monkeypatch.setattr(bench, "_prep_full_vae_flux2", recorder.flux2)
    monkeypatch.setattr(bench, "_prep_full_vae_flux3", recorder.flux3)
    monkeypatch.setattr(ab, "_save_png", lambda image, target: target.write_bytes(b"png"))
    out = tmp_path / "out"
    args = argparse.Namespace(
        worker="vanilla_vae",
        latent=latent,
        out_dir=out,
        reference_quantize=reference_quantize,
        flux3_reference=flux3_reference,
    )
    assert ab._worker_main(args) == 0
    return recorder


def _save_latent(path: Path, metadata: dict[str, str] | None) -> Path:
    mx.save_safetensors(
        str(path),
        {
            "latent": mx.zeros((1, 6, 128)),
            "height": mx.array([32], dtype=mx.int32),
            "width": mx.array([48], dtype=mx.int32),
        },
        metadata=metadata,
    )
    return path


@pytest.mark.parametrize(
    ("recorded_quantize", "expected_quantize"), [("bf16", None), ("8", 8), (None, None)]
)
def test_the_full_vae_reference_decodes_a_flux3_latent_with_its_own_family(
    monkeypatch, tmp_path: Path, recorded_quantize: str | None, expected_quantize: int | None
) -> None:
    """Catches: a FLUX 3 latent decoded by the FLUX.2 Klein VAE path, the Base family dropped on
    the way, and a reference built at a weight precision other than the capture's."""
    import scripts.ab_taef2_bn_domain as ab

    metadata = {"family": "flux3-image-klein-base"}
    if recorded_quantize is not None:
        metadata["quantize"] = recorded_quantize
    latent = _save_latent(tmp_path / "f3.safetensors", metadata)

    recorder = _run_reference_worker(monkeypatch, tmp_path, latent)

    assert recorder.calls == [
        ("flux3", {"family": "flux3-image-klein-base", "quantize": expected_quantize})
    ]
    result = json.loads(ab._unit_result_path(tmp_path / "out", "f3", "vanilla_vae").read_text())
    assert result["reference"] == {
        "family": "flux3-image-klein-base",
        "quantize": expected_quantize,
        "decode_mode": "fake-decode-mode",
    }


def test_a_latent_without_a_family_keeps_the_flux2_klein_reference(monkeypatch, tmp_path) -> None:
    """Catches: the committed FLUX.2 Klein fixture (header metadata null) routed anywhere but the
    FLUX.2 Klein path it was always decoded with, at its historical 4 bits."""
    import scripts.ab_taef2_bn_domain as ab

    recorder = _run_reference_worker(monkeypatch, tmp_path, _COMMITTED_FLUX2_FIXTURE)

    assert recorder.calls == [("flux2", {"height": 512, "width": 512, "quantize": 4})]
    result = json.loads(
        ab._unit_result_path(tmp_path / "out", "flux2_klein_base_4b", "vanilla_vae").read_text()
    )
    assert result["reference"] == {
        "family": "flux2-klein",
        "quantize": 4,
        "decode_mode": "fake-decode-mode",
    }


@pytest.mark.parametrize(("flag", "expected_quantize"), [("bf16", None), ("8", 8), ("4", 4)])
def test_reference_quantize_reaches_the_flux2_reference(
    monkeypatch, tmp_path: Path, flag: str, expected_quantize: int | None
) -> None:
    """Catches: `--reference-quantize` ignored for FLUX.2 Klein, so the reference VAE keeps its
    4-bit attention Linears while the record (or the run plan) says bf16."""
    recorder = _run_reference_worker(
        monkeypatch, tmp_path, _COMMITTED_FLUX2_FIXTURE, reference_quantize=flag
    )

    assert recorder.calls == [
        ("flux2", {"height": 512, "width": 512, "quantize": expected_quantize})
    ]


def test_reference_quantize_overrides_the_flux3_capture_precision(monkeypatch, tmp_path) -> None:
    """Catches: a FLUX 3 reference that keeps the capture's 8 bits when bf16 was asked for."""
    latent = _save_latent(
        tmp_path / "f3.safetensors", {"family": "flux3-image-klein", "quantize": "8"}
    )

    recorder = _run_reference_worker(monkeypatch, tmp_path, latent, reference_quantize="bf16")

    assert recorder.calls == [("flux3", {"family": "flux3-image-klein", "quantize": None})]


def test_metadata_without_a_family_is_refused_not_read_as_flux2(monkeypatch, tmp_path) -> None:
    """Catches: a flux1 / krea2 / z-image capture (metadata present, no `family`) decoded by the
    FLUX.2 Klein reference as if it were the committed fixture."""
    from mlx_taef.errors import TaefError

    latent = _save_latent(tmp_path / "k2.safetensors", {"variant": "krea-2-turbo", "seed": "42"})

    with pytest.raises(TaefError, match="family"):
        _run_reference_worker(monkeypatch, tmp_path, latent)


def test_a_flux2_klein_capture_with_its_family_keeps_the_flux2_reference(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: a new FLUX.2 Klein capture (family field present) treated as FLUX 3."""
    latent = _save_latent(tmp_path / "f2.safetensors", {"family": "flux2-klein", "quantize": "4"})

    recorder = _run_reference_worker(monkeypatch, tmp_path, latent)

    assert recorder.calls == [("flux2", {"height": 32, "width": 48, "quantize": 4})]


def test_an_unknown_family_stops_the_reference_before_any_model_is_built(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: a latent from a family this script does not know decoded by a guessed model."""
    from mlx_taef.errors import TaefError

    latent = _save_latent(tmp_path / "f9.safetensors", {"family": "flux9-klein"})

    with pytest.raises(TaefError, match="flux9-klein"):
        _run_reference_worker(monkeypatch, tmp_path, latent)


_REV_PARSE = ("rev-parse", "HEAD")
# The dirty check must be scoped to the source paths: the harnesses rewrite tracked files under
# `_artifacts/` while they run, and `-z` keeps paths unquoted with renames as two fields.
_STATUS = ("status", "--porcelain", "-z", "--", "src", "scripts", "pyproject.toml", "uv.lock")


def _fake_git(rev_parse: str | None, status: str | None):
    """A stand-in for run_showcase._git_stdout that answers only the exact argv it expects; any
    other git call (a dropped pathspec, a missing `-z`) fails the test."""
    outputs = {_REV_PARSE: rev_parse, _STATUS: status}

    def _git_stdout(*argv: str) -> str | None:
        assert argv in outputs, f"unexpected git call: {argv}"
        return outputs[argv]

    return _git_stdout


def _environment_with(monkeypatch, rev_parse: str | None, status: str | None) -> dict[str, object]:
    from datetime import UTC, datetime

    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs

    # run_showcase's hardware block also carries its own recipe (4-bit, bf16); the A/B record
    # must not inherit it.
    monkeypatch.setattr(
        rs,
        "_build_hardware_metadata",
        lambda: {"chip": "Apple M1 Max", "quantize": 4, "generation_dtype": "bf16"},
    )
    monkeypatch.setattr(rs, "_git_stdout", _fake_git(rev_parse, status))
    monkeypatch.setattr(ab, "_package_version", lambda pkg: f"{pkg} 9.9.9")
    monkeypatch.setattr(ab, "_utc_now", lambda: datetime(2026, 11, 23, 15, 4, 5, tzinfo=UTC))
    return ab._environment()


def test_environment_is_the_complete_evidence_record(monkeypatch) -> None:
    """Catches: a result that omits the MLX, mflux or mlx-taef version, hardware, UTC date, commit
    or the dirty flag; a dirty-file list that loses the first character of an unstaged path; and
    a rename whose old path is lost or read as a status line of its own."""
    env = _environment_with(
        monkeypatch,
        "0123abcd\n",
        " M scripts/ab_taef2_bn_domain.py\0?? src/mlx_taef/naïve new.py\0"
        "R  src/mlx_taef/renamed.py\0src/mlx_taef/old.py\0",
    )

    assert env["mlx"] == "mlx 9.9.9"
    assert env["mflux"] == "mflux 9.9.9"
    assert env["mlx-taef"] == "mlx-taef 9.9.9"
    assert env["hardware"] == {"chip": "Apple M1 Max"}
    assert env["date_utc"] == "2026-11-23T15:04:05Z"
    assert env["git_commit"] == "0123abcd"
    assert env["git_dirty"] is True
    assert env["git_dirty_files"] == [
        "scripts/ab_taef2_bn_domain.py",
        "src/mlx_taef/naïve new.py",
        "src/mlx_taef/renamed.py",
        "src/mlx_taef/old.py",
    ]
    assert env["git_dirty_scope"] == ["src", "scripts", "pyproject.toml", "uv.lock"]


def test_environment_drops_the_showcase_recipe_keys_from_hardware(monkeypatch) -> None:
    """Catches: every A/B record claiming `quantize: 4` / `generation_dtype: bf16` from
    run_showcase's hardware block, whatever precision the reference actually ran at."""
    env = _environment_with(monkeypatch, "0123abcd\n", "")

    assert "quantize" not in env["hardware"]
    assert "generation_dtype" not in env["hardware"]


def test_environment_reads_clean_as_not_dirty_with_no_files(monkeypatch) -> None:
    """Catches: a clean tree reported dirty (or with a phantom empty file name)."""
    env = _environment_with(monkeypatch, "0123abcd\n", "")

    assert env["git_dirty"] is False
    assert env["git_dirty_files"] == []


def test_environment_without_git_says_unknown_not_clean(monkeypatch) -> None:
    """Catches: a run outside a git checkout recorded as a clean commit."""
    env = _environment_with(monkeypatch, None, None)

    assert env["git_commit"] is None
    assert env["git_dirty"] is None
    assert env["git_dirty_files"] is None


def test_every_unit_result_carries_the_environment_and_latent_metadata(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: unit results published without the evidence record (only the report had it),
    and a unit result that does not say which capture recipe made its latent."""
    import scripts.ab_taef2_bn_domain as ab

    latent = _save_latent(
        tmp_path / "f3.safetensors", {"family": "flux3-image-klein", "num_steps": "16"}
    )
    _run_reference_worker(monkeypatch, tmp_path, latent)

    result = json.loads(ab._unit_result_path(tmp_path / "out", "f3", "vanilla_vae").read_text())
    assert result["environment"] == {"fake": "environment"}
    assert result["latent_metadata"] == {"family": "flux3-image-klein", "num_steps": "16"}
    # The resume reads what the worker wrote: a key renamed on one side re-runs every unit.
    assert (
        ab._rerun_reason(
            tmp_path / "out",
            "f3",
            "vanilla_vae",
            latent_sha256=ab._sha256(latent),
            current={"fake": "environment"},
        )
        is None
    )


def test_a_failed_unit_stub_carries_the_environment(tmp_path: Path, monkeypatch) -> None:
    """Catches: the failure record (what the run plan reads first after an abort) written
    without the versions, hardware, date and commit it failed on."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    monkeypatch.setattr(ab.subprocess, "run", _fake_worker_factory("vanilla_vae"))
    monkeypatch.setattr(ab, "_environment", lambda: {"fake": "environment"})
    out = tmp_path / "out"

    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 1

    staged = json.loads(
        ab._unit_result_path(
            ab._staging_dir(out, ab._sha256(latent)), "lat", "vanilla_vae"
        ).read_text()
    )
    assert staged["status"] == "failed"
    assert staged["environment"] == {"fake": "environment"}


def _launch_recorder(fail_on: tuple[str, str] | None = None):
    """Fake worker launcher that records (latent stem, condition); fails one unit if asked."""
    launched: list[tuple[str, str]] = []
    ok = _fake_worker_factory(None)

    def _run(cmd: list[str], **kwargs: object):
        import subprocess

        unit = (Path(cmd[cmd.index("--latent") + 1]).stem, cmd[cmd.index("--worker") + 1])
        launched.append(unit)
        if unit == fail_on:
            return subprocess.CompletedProcess(cmd, 70)
        return ok(cmd)

    return launched, _run


def _two_latents(tmp_path: Path) -> tuple[Path, Path]:
    klein, flux3 = tmp_path / "klein.safetensors", tmp_path / "flux3.safetensors"
    klein.write_bytes(b"flux2 klein latent")
    flux3.write_bytes(b"flux3 latent")
    return klein, flux3


def test_several_latents_run_one_worker_per_latent_and_condition_and_publish_each(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a multi-latent run that scores only the first latent, shares one report between
    latents, or runs a condition once for all latents."""
    import scripts.ab_taef2_bn_domain as ab

    klein, flux3 = _two_latents(tmp_path)
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)
    out = tmp_path / "out"

    argv = ["--latent", str(klein), "--latent", str(flux3), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 0

    assert launched == [
        ("klein", "vanilla_vae"),
        ("klein", "bn_inverse"),
        ("klein", "identity"),
        ("flux3", "vanilla_vae"),
        ("flux3", "bn_inverse"),
        ("flux3", "identity"),
    ]
    for latent in (klein, flux3):
        report = json.loads((out / f"{latent.stem}.report.json").read_text())
        assert report["latent_sha256"] == ab._sha256(latent)
        assert {u["latent_sha256"] for u in report["units"].values()} == {ab._sha256(latent)}
    assert [p for p in out.iterdir() if p.is_dir()] == []


def test_a_multi_latent_rerun_skips_finished_units_and_redoes_only_the_missing_one(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: resume logic that reloads every model of every latent after one image is lost."""
    import scripts.ab_taef2_bn_domain as ab

    klein, flux3 = _two_latents(tmp_path)
    _, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)
    out = tmp_path / "out"
    argv = ["--latent", str(klein), "--latent", str(flux3), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 0
    ab._unit_image_path(out, "flux3", "identity").unlink()

    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    assert ab.main(argv) == 0

    assert launched == [("flux3", "identity")]


def test_a_failed_latent_stops_its_own_units_while_the_other_latent_is_still_scored(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a failure in one latent either swallowed (exit 0) or carried on into that
    latent's remaining units, and the other latent's units left unmeasured.

    Rule: a latent stops at its first failed unit (as a single-latent run does); the next latent
    still runs; the exit code is nonzero when any latent failed."""
    import scripts.ab_taef2_bn_domain as ab

    klein, flux3 = _two_latents(tmp_path)
    launched, run = _launch_recorder(fail_on=("klein", "bn_inverse"))
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)
    out = tmp_path / "out"

    argv = ["--latent", str(klein), "--latent", str(flux3), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 1

    assert launched == [
        ("klein", "vanilla_vae"),
        ("klein", "bn_inverse"),
        ("flux3", "vanilla_vae"),
        ("flux3", "bn_inverse"),
        ("flux3", "identity"),
    ]
    assert not (out / "klein.report.json").exists()
    assert ab._is_published(out, "flux3", ab._sha256(flux3), current={})


def test_two_latents_with_the_same_stem_are_refused_before_any_worker_starts(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: two latents whose published files share names (`<stem>.<condition>.png`), so the
    second overwrites the first latent's images and report."""
    import scripts.ab_taef2_bn_domain as ab

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = tmp_path / "a" / "lat.safetensors", tmp_path / "b" / "lat.safetensors"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)

    with pytest.raises(SystemExit):
        ab.main(
            [
                "--latent",
                str(first),
                "--latent",
                str(second),
                "--out-dir",
                str(tmp_path / "o"),
                "--no-lpips",
            ]
        )

    assert launched == []


def test_a_worker_started_by_the_orchestrator_receives_its_one_latent_as_a_path(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: `--latent` collected as a list (for several latents) reaching the worker as a
    list, which fails in every real worker before any decode (`list` has no `.stem`)."""
    import scripts.ab_taef2_bn_domain as ab

    seen: list[object] = []
    monkeypatch.setattr(ab, "_worker_main", lambda args: seen.append(args.latent) or 0)
    latent = tmp_path / "lat.safetensors"

    argv = ["--worker", "identity", "--latent", str(latent), "--out-dir", str(tmp_path)]
    assert ab.main(argv) == 0

    assert seen == [latent]


# ---------------------------------------------------------------------------
# Resume only what still describes this code; records say exactly what ran
# ---------------------------------------------------------------------------

_ENV_A = {"git_commit": "aaaa1111", "mflux": "0.24.0", "mlx": "0.31.0"}


@pytest.mark.parametrize(
    ("field", "new_value"),
    [("git_commit", "bbbb2222"), ("mflux", "0.25.0"), ("mlx", "0.32.0")],
)
def test_a_published_unit_from_another_commit_or_version_is_measured_again(
    tmp_path: Path, monkeypatch, field: str, new_value: str
) -> None:
    """Catches: a resume that reuses a unit measured on another commit or mflux/mlx version, so
    one report mixes units from different code and names only the last run's environment."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    out = tmp_path / "out"
    env = dict(_ENV_A)
    monkeypatch.setattr(ab, "_environment", lambda: dict(env))
    _, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 0

    env[field] = new_value
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    assert ab.main(argv) == 0

    assert [condition for _, condition in launched] == list(ab.CONDITIONS)
    report = json.loads((out / "lat.report.json").read_text())
    assert sorted(report["rerun"]) == sorted(ab.CONDITIONS)
    for reason in report["rerun"].values():
        assert field in reason
        assert _ENV_A[field] in reason
        assert new_value in reason
    assert {u["environment"][field] for u in report["units"].values()} == {new_value}


def test_a_staged_unit_from_another_commit_is_measured_again(tmp_path: Path, monkeypatch) -> None:
    """Catches: a resume from staging (after a failed unit) that keeps a staged `ok` unit decoded
    by an older commit and publishes it next to units from the new one."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    out = tmp_path / "out"
    env = dict(_ENV_A)
    monkeypatch.setattr(ab, "_environment", lambda: dict(env))
    _, run = _launch_recorder(fail_on=("lat", "bn_inverse"))
    monkeypatch.setattr(ab.subprocess, "run", run)
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 1

    env["git_commit"] = "bbbb2222"
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    assert ab.main(argv) == 0

    assert [condition for _, condition in launched] == list(ab.CONDITIONS)
    report = json.loads((out / "lat.report.json").read_text())
    assert "aaaa1111" in report["rerun"]["vanilla_vae"]


def test_recover_keeps_a_stale_staged_image_instead_of_the_published_one(tmp_path: Path) -> None:
    """Catches: resume copying the same-stem published image (here another latent's) over a
    staged unit's own image when only its freshness is wrong, so the staged result and image
    describe different latents. The published image may only fill a staged image that is gone."""
    import scripts.ab_taef2_bn_domain as ab
    from PIL import Image

    sha = "a" * 64
    out = tmp_path / "out"
    staging = ab._staging_dir(out, sha)
    staging.mkdir(parents=True)
    ab._unit_result_path(staging, "lat", "vanilla_vae").write_text(
        json.dumps({"status": "ok", "latent_sha256": sha, "environment": dict(_ENV_A)})
    )
    Image.new("RGB", (16, 16), (10, 10, 10)).save(
        ab._unit_image_path(staging, "lat", "vanilla_vae")
    )
    staged_image = ab._unit_image_path(staging, "lat", "vanilla_vae").read_bytes()
    ab._unit_result_path(out, "lat", "vanilla_vae").write_text(
        json.dumps({"status": "ok", "latent_sha256": "b" * 64, "environment": dict(_ENV_A)})
    )
    Image.new("RGB", (16, 16), (200, 200, 200)).save(ab._unit_image_path(out, "lat", "vanilla_vae"))

    ab._recover_into_staging(staging, out, "lat", sha, current={**_ENV_A, "git_commit": "bbbb2222"})

    assert ab._unit_image_path(staging, "lat", "vanilla_vae").read_bytes() == staged_image


def test_a_first_run_in_a_fresh_out_dir_reports_nothing_as_rerun(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: `rerun` naming units that were never measured ("no result"), so a first run
    reads as if every unit had been redone."""
    assert _orchestrate(tmp_path, monkeypatch, b"a latent", fail_on=None) == 0

    report = json.loads((tmp_path / "out" / "lat.report.json").read_text())
    assert report["rerun"] == {}


def test_rerun_names_the_stale_and_failed_units_but_not_the_never_measured_one(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a resume after a failed unit listing the unit that never ran next to the ones
    it really redoes (the stale `ok` unit and the failed one)."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    out = tmp_path / "out"
    env = dict(_ENV_A)
    monkeypatch.setattr(ab, "_environment", lambda: dict(env))
    _, run = _launch_recorder(fail_on=("lat", "bn_inverse"))
    monkeypatch.setattr(ab.subprocess, "run", run)
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    assert ab.main(argv) == 1

    env["git_commit"] = "bbbb2222"
    _, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    assert ab.main(argv) == 0

    report = json.loads((out / "lat.report.json").read_text())
    assert sorted(report["rerun"]) == ["bn_inverse", "vanilla_vae"]
    assert report["rerun"]["bn_inverse"] == "status 'failed'"


def test_a_published_result_without_commit_or_versions_is_measured_again(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: the 2026-09-17 FLUX.2 fixture result (unit results with no commit or versions)
    skipped as already measured and its old scores reprinted as this run's."""
    import scripts.ab_taef2_bn_domain as ab
    from PIL import Image

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    out = tmp_path / "out"
    out.mkdir()
    sha = ab._sha256(latent)
    for condition in ab.CONDITIONS:
        ab._unit_result_path(out, "lat", condition).write_text(
            json.dumps({"status": "ok", "condition": condition, "latent_sha256": sha})
        )
        Image.new("RGB", (16, 16), (90, 90, 90)).save(ab._unit_image_path(out, "lat", condition))
    (out / "lat.report.json").write_text(
        json.dumps({"latent_sha256": sha, "scores": {}, "verdict": {"winner": "identity"}})
    )
    monkeypatch.setattr(ab, "_environment", lambda: dict(_ENV_A))
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)

    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 0

    assert [condition for _, condition in launched] == list(ab.CONDITIONS)
    report = json.loads((out / "lat.report.json").read_text())
    assert {u["environment"]["git_commit"] for u in report["units"].values()} == {"aaaa1111"}


def test_reference_quantize_is_forwarded_to_the_reference_worker(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: `--reference-quantize` parsed by the orchestrator but never handed to the worker
    subprocess, so the reference silently runs at its default precision."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    cmds: list[list[str]] = []
    ok = _fake_worker_factory(None)
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or ok(cmd))
    monkeypatch.setattr(ab, "_environment", dict)
    argv = ["--latent", str(latent), "--out-dir", str(tmp_path / "out"), "--no-lpips"]

    assert ab.main([*argv, "--reference-quantize", "bf16"]) == 0

    vanilla = next(c for c in cmds if c[c.index("--worker") + 1] == "vanilla_vae")
    assert vanilla[vanilla.index("--reference-quantize") + 1] == "bf16"


def test_reference_quantize_accepts_only_4_8_or_bf16(tmp_path: Path, monkeypatch) -> None:
    """Catches: a typo such as `--reference-quantize 16` accepted and handed to a worker."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)
    argv = ["--latent", str(latent), "--out-dir", str(tmp_path / "o"), "--no-lpips"]

    with pytest.raises(SystemExit):
        ab.main([*argv, "--reference-quantize", "16"])

    assert launched == []


def test_metadata_without_a_family_leaves_a_failed_stub_and_exit_1(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a refused latent (metadata without `family`) crashing the orchestrator, or
    leaving no failed record, instead of the usual stub and nonzero exit."""
    import subprocess

    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(ab, "_environment", dict)

    from mlx_taef.errors import TaefError

    raised: list[Exception] = []

    def _in_process_worker(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        try:
            code = ab.main(cmd[2:])
        except Exception as exc:  # the real subprocess exits 1 on an uncaught exception
            raised.append(exc)
            code = 1
        return subprocess.CompletedProcess(cmd, code)

    monkeypatch.setattr(ab.subprocess, "run", _in_process_worker)
    latent = _save_latent(tmp_path / "k2.safetensors", {"variant": "krea-2-turbo"})
    out = tmp_path / "out"

    assert ab.main(["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]) == 1

    staging = ab._staging_dir(out, ab._sha256(latent))
    stub = json.loads(ab._unit_result_path(staging, "k2", "vanilla_vae").read_text())
    assert stub["status"] == "failed"
    assert stub["returncode"] == 1
    # The worker refused the latent itself; a guard tripping on a real model would also exit 1.
    assert [type(exc) for exc in raised] == [TaefError]
    assert "family" in str(raised[0])


def test_a_missing_latent_is_refused_before_any_worker_starts(tmp_path: Path, monkeypatch) -> None:
    """Catches: a typo in the second `--latent` found only after the first latent's three models
    have been loaded and measured."""
    import scripts.ab_taef2_bn_domain as ab

    present = tmp_path / "present.safetensors"
    present.write_bytes(b"a latent")
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)

    with pytest.raises(SystemExit):
        ab.main(
            [
                "--latent",
                str(present),
                "--latent",
                str(tmp_path / "missing.safetensors"),
                "--out-dir",
                str(tmp_path / "o"),
                "--no-lpips",
            ]
        )

    assert launched == []


def test_stems_that_differ_only_in_case_are_refused(tmp_path: Path, monkeypatch) -> None:
    """Catches: `Lat` and `lat` accepted as distinct on macOS's case-insensitive file system,
    where `Lat.identity.png` and `lat.identity.png` are the same file."""
    import scripts.ab_taef2_bn_domain as ab

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = tmp_path / "a" / "Lat.safetensors", tmp_path / "b" / "lat.safetensors"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)

    with pytest.raises(SystemExit):
        ab.main(
            [
                "--latent",
                str(first),
                "--latent",
                str(second),
                "--out-dir",
                str(tmp_path / "o"),
                "--no-lpips",
            ]
        )

    assert launched == []


# ---------------------------------------------------------------------------
# Round trip: a FLUX 3 capture through both TAEF2 arms
# ---------------------------------------------------------------------------


class _FakeFlux3Klein:
    """Stands in for mflux's Flux3Klein inside the capture: fires the after-loop callback with a
    packed bf16 latent and carries non-trivial batch-norm statistics."""

    def __init__(self, *, quantize: int | None, model_config: object) -> None:
        from types import SimpleNamespace

        from mflux.callbacks.callback_registry import CallbackRegistry

        self.callbacks = CallbackRegistry()
        self.vae = SimpleNamespace(
            bn=SimpleNamespace(
                running_mean=mx.arange(128, dtype=mx.float32) / 8.0,
                running_var=mx.arange(1, 129, dtype=mx.float32) / 4.0,
            )
        )

    def generate_image(self, *, seed, prompt, num_inference_steps, height, width, guidance):
        tokens = (height // 16) * (width // 16)
        latent = (mx.arange(tokens * 128).reshape(1, tokens, 128) / 1000.0).astype(mx.bfloat16)
        for cb in self.callbacks.after_loop_callbacks():
            cb.call_after_loop(seed=seed, prompt=prompt, latents=latent, config=None)


class _RecordingTAEF2:
    """A TAEF2 decoder that checks the input contract and keeps what it was given."""

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def decode_image(self, latent: mx.array) -> mx.array:
        # 64x64 pixels -> FLUX.2/FLUX 3 latent grid 8x8 with 32 channels, NHWC.
        assert tuple(latent.shape) == (1, 8, 8, 32)
        assert mx.issubdtype(latent.dtype, mx.floating)
        self.inputs.append(np.array(latent.astype(mx.float32)))
        return mx.zeros((1, 64, 64, 3), dtype=mx.uint8)


def test_a_flux3_capture_decodes_through_both_taef2_arms(monkeypatch, tmp_path: Path) -> None:
    """Catches: a capture file the TAEF2 arms cannot read (keys, shapes, layout), both arms fed
    the same domain, and a TAEF2 result that claims a full-VAE reference precision."""
    import argparse

    import mflux.models.flux3.variants.txt2img.flux3_klein as flux3_module
    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs
    from scripts import _capture_latent

    from mlx_taef.api import TAEF2

    monkeypatch.setattr(flux3_module, "Flux3Klein", _FakeFlux3Klein)
    monkeypatch.setattr(_capture_latent, "_install_memory_caps", lambda: None)
    captures = tmp_path / "captures"
    capture_argv = ["--variant", "flux3-image-klein", "--out-dir", str(captures)]
    assert _capture_latent.main([*capture_argv, "--height", "64", "--width", "64"]) == 0
    latent = captures / "flux3_image_klein.safetensors"

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    decoder = _RecordingTAEF2()
    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(lambda cls, **kw: decoder))
    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(ab, "_environment", lambda: {"fake": "environment"})
    out = tmp_path / "out"

    for condition in ("identity", "bn_inverse"):
        args = argparse.Namespace(
            worker=condition,
            latent=latent,
            out_dir=out,
            reference_quantize=None,
            flux3_reference=None,
        )
        assert ab._worker_main(args) == 0
        result = json.loads(ab._unit_result_path(out, latent.stem, condition).read_text())
        assert result["status"] == "ok"
        assert "reference" not in result
        assert "reference_info" not in result
        assert ab._unit_image_path(out, latent.stem, condition).exists()

    assert len(decoder.inputs) == 2
    assert not np.allclose(decoder.inputs[0], decoder.inputs[1])


@pytest.mark.parametrize(
    ("recorded_quantize", "flag", "expected_quantize", "expected_source"),
    [
        ("bf16", None, None, "vae-only"),
        (None, None, None, "vae-only"),
        ("8", None, 8, "full-model"),
        ("4", None, 4, "full-model"),
        ("bf16", "full-model", None, "full-model"),
        ("bf16", "vae-only", None, "vae-only"),
        ("8", "vae-only", 8, "vae-only"),
    ],
)
def test_flux3_reference_defaults_to_vae_only_for_bf16_and_follows_the_flag(
    monkeypatch,
    tmp_path: Path,
    recorded_quantize: str | None,
    flag: str | None,
    expected_quantize: int | None,
    expected_source: str,
) -> None:
    """Catches: a bf16 FLUX 3 latent still building the whole Flux3Klein by default, a quantized
    capture sent to the bf16-only VAE path by default (it would be refused), and
    `--flux3-reference` ignored by the worker. An explicit vae-only on an 8-bit capture is
    passed on as asked; the prep refuses it."""
    metadata = {"family": "flux3-image-klein"}
    if recorded_quantize is not None:
        metadata["quantize"] = recorded_quantize
    latent = _save_latent(tmp_path / "f3.safetensors", metadata)

    recorder = _run_reference_worker(monkeypatch, tmp_path, latent, flux3_reference=flag)

    assert recorder.calls == [
        ("flux3", {"family": "flux3-image-klein", "quantize": expected_quantize})
    ]
    assert recorder.flux3_sources == [expected_source]


@pytest.mark.parametrize("flag", ["vae-only", "full-model"])
def test_flux3_reference_leaves_a_flux2_latent_on_its_own_reference(
    monkeypatch, tmp_path: Path, flag: str
) -> None:
    """Catches: `--flux3-reference` (given once for a run that also scores the FLUX.2 fixture)
    changing or refusing the FLUX.2 Klein reference."""
    recorder = _run_reference_worker(
        monkeypatch, tmp_path, _COMMITTED_FLUX2_FIXTURE, flux3_reference=flag
    )

    assert recorder.calls == [("flux2", {"height": 512, "width": 512, "quantize": 4})]
    assert recorder.flux3_sources == []


def test_the_flux3_reference_record_is_the_preps_own_with_its_source(
    monkeypatch, tmp_path: Path
) -> None:
    """Catches: the worker dropping or rewriting the prep's record, so a vae-only reference is
    written down without its source, revision or file hashes."""
    import scripts.ab_taef2_bn_domain as ab
    import scripts.bench_decode as bench

    info = {
        "family": "flux3-image-klein",
        "quantize": None,
        "decode_mode": _FAKE_DECODE_MODE,
        "source": "vae-only",
        "repo_id": "black-forest-labs/flux-3-image-klein",
        "file_pattern": "vae/*.safetensors",
        "revision": "8454017f9ebaada30c998fccd9f67a80c7580f68",
        "revision_pinned": "8454017f9ebaada30c998fccd9f67a80c7580f68",
        "vae_files_sha256": {"vae/diffusion_pytorch_model.safetensors": "ab" * 32},
    }
    latent = _save_latent(tmp_path / "f3.safetensors", {"family": "flux3-image-klein"})
    recorder = _ReferenceRecorder()

    def _prep(latent, height, width, *, family, quantize, source="full-model"):
        recorder.flux3(latent, height, width, family=family, quantize=quantize, source=source)
        return _thunk_with_info(dict(info))

    monkeypatch.setattr(bench, "_prep_full_vae_flux3", _prep)
    _run_reference_worker_with(monkeypatch, tmp_path, latent)

    result = json.loads(ab._unit_result_path(tmp_path / "out", "f3", "vanilla_vae").read_text())
    assert result["reference"] == info
    assert recorder.flux3_sources == ["vae-only"]


def _run_reference_worker_with(monkeypatch, tmp_path: Path, latent: Path) -> None:
    """`_run_reference_worker` without replacing the preps (the caller already did)."""
    import argparse

    import scripts.ab_taef2_bn_domain as ab
    import scripts.run_showcase as rs

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(ab, "_environment", lambda: {"fake": "environment"})
    monkeypatch.setattr(ab, "_save_png", lambda image, target: target.write_bytes(b"png"))
    args = argparse.Namespace(
        worker="vanilla_vae",
        latent=latent,
        out_dir=tmp_path / "out",
        reference_quantize=None,
        flux3_reference=None,
    )
    assert ab._worker_main(args) == 0


@pytest.mark.parametrize("flag", ["vae-only", "full-model"])
def test_flux3_reference_is_forwarded_to_the_reference_worker_only(
    tmp_path: Path, monkeypatch, flag: str
) -> None:
    """Catches: `--flux3-reference` parsed by the orchestrator but never handed to the reference
    worker subprocess (the reference then runs at its default source), or handed to a TAEF
    worker, whose parser has nothing to do with it."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    cmds: list[list[str]] = []
    ok = _fake_worker_factory(None)
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or ok(cmd))
    monkeypatch.setattr(ab, "_environment", dict)
    argv = ["--latent", str(latent), "--out-dir", str(tmp_path / "out"), "--no-lpips"]

    assert ab.main([*argv, "--flux3-reference", flag]) == 0

    by_condition = {c[c.index("--worker") + 1]: c for c in cmds}
    vanilla = by_condition["vanilla_vae"]
    assert vanilla[vanilla.index("--flux3-reference") + 1] == flag
    assert all("--flux3-reference" not in by_condition[c] for c in ("identity", "bn_inverse"))


def test_flux3_reference_not_given_is_not_forwarded(tmp_path: Path, monkeypatch) -> None:
    """Catches: the orchestrator forwarding a hard-coded source when none was asked for, which
    would send a quantized FLUX 3 capture to the bf16-only VAE path."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    cmds: list[list[str]] = []
    ok = _fake_worker_factory(None)
    monkeypatch.setattr(ab.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or ok(cmd))
    monkeypatch.setattr(ab, "_environment", dict)

    assert ab.main(["--latent", str(latent), "--out-dir", str(tmp_path / "o"), "--no-lpips"]) == 0

    assert cmds
    assert all("--flux3-reference" not in c for c in cmds)


def test_flux3_reference_accepts_only_vae_only_or_full_model(tmp_path: Path, monkeypatch) -> None:
    """Catches: a typo such as `--flux3-reference vae_only` accepted and handed to a worker."""
    import scripts.ab_taef2_bn_domain as ab

    latent = tmp_path / "lat.safetensors"
    latent.write_bytes(b"a latent")
    launched, run = _launch_recorder()
    monkeypatch.setattr(ab.subprocess, "run", run)
    monkeypatch.setattr(ab, "_environment", dict)
    argv = ["--latent", str(latent), "--out-dir", str(tmp_path / "o"), "--no-lpips"]

    with pytest.raises(SystemExit):
        ab.main([*argv, "--flux3-reference", "vae_only"])

    assert launched == []


# ---------------------------------------------------------------------------
# A reference unit is reused only when it was built the way this run asks for
# ---------------------------------------------------------------------------


class _EchoPreps:
    """Both full-VAE preps, recording the reference the worker asked for the way the real preps
    do: FLUX.2 Klein's source follows its precision (bf16 loads only the VAE file, anything else
    builds the whole model); FLUX 3's is the source the worker passed."""

    @staticmethod
    def _thunk(info: dict[str, object]):
        def _decode():
            return mx.zeros((1, 16, 16, 3), dtype=mx.uint8)

        _decode.reference_info = info  # type: ignore[attr-defined]
        return _decode

    def flux2(self, latent, height, width, *, quantize=4):
        source = "vae-only" if quantize is None else "full-model"
        return self._thunk(
            {"family": "flux2-klein", "quantize": quantize, "decode_mode": _FAKE_DECODE_MODE}
            | {"source": source}
        )

    def flux3(self, latent, height, width, *, family, quantize, source="full-model"):
        return self._thunk(
            {"family": family, "quantize": quantize, "decode_mode": _FAKE_DECODE_MODE}
            | {"source": source}
        )


def _ab_with_the_real_reference_worker(monkeypatch, env: dict[str, object]) -> list[str]:
    """Route `ab.main` through the real reference worker (in process, preps replaced by
    `_EchoPreps`) and the fake TAEF2 workers; return the list the launched conditions go into."""
    import subprocess

    import scripts.ab_taef2_bn_domain as ab
    import scripts.bench_decode as bench
    import scripts.run_showcase as rs

    class _FakeWatchdog:
        policy: ClassVar[dict[str, object]] = {}
        observed: ClassVar[dict[str, object]] = {}

        def stop(self) -> None:
            pass

    preps = _EchoPreps()
    monkeypatch.setattr(rs, "_install_live_watchdog", lambda *a, **kw: _FakeWatchdog())
    monkeypatch.setattr(ab, "_install_worker_limits", lambda condition: 7)
    monkeypatch.setattr(ab, "_environment", lambda: dict(env))
    monkeypatch.setattr(bench, "_prep_full_vae_flux2", preps.flux2)
    monkeypatch.setattr(bench, "_prep_full_vae_flux3", preps.flux3)
    taef_worker = _fake_worker_factory(None)
    launched: list[str] = []

    def _run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        condition = cmd[cmd.index("--worker") + 1]
        launched.append(condition)
        if condition == "vanilla_vae":
            return subprocess.CompletedProcess(cmd, ab.main(cmd[2:]))
        return taef_worker(cmd)

    monkeypatch.setattr(ab.subprocess, "run", _run)
    return launched


_FLUX3_BF16 = {"family": "flux3-image-klein"}
_FLUX3_8BIT = {"family": "flux3-image-klein", "quantize": "8"}


@pytest.mark.parametrize(
    ("metadata", "first", "second", "reason", "new_reference"),
    [
        # The committed FLUX.2 Klein fixture: published at its default 4 bits, then bf16 asked.
        (
            None,
            [],
            ["--reference-quantize", "bf16"],
            "reference 4 -> bf16, full-model -> vae-only",
            {"quantize": None, "source": "vae-only"},
        ),
        # A bf16 FLUX 3 capture: the whole model first, then the VAE files alone (the default).
        (
            _FLUX3_BF16,
            ["--flux3-reference", "full-model"],
            [],
            "reference full-model -> vae-only",
            {"quantize": None, "source": "vae-only"},
        ),
        # An 8-bit FLUX 3 capture: its own precision first, then bf16 through the same full model.
        (
            _FLUX3_8BIT,
            [],
            ["--reference-quantize", "bf16", "--flux3-reference", "full-model"],
            "reference 8 -> bf16",
            {"quantize": None, "source": "full-model"},
        ),
    ],
)
def test_a_published_reference_built_another_way_is_measured_again(
    tmp_path: Path,
    monkeypatch,
    metadata: dict[str, str] | None,
    first: list[str],
    second: list[str],
    reason: str,
    new_reference: dict[str, object],
) -> None:
    """Catches: `--reference-quantize` or `--flux3-reference` changed between two runs into the
    same out-dir, and the published reference (another precision or source) reused with
    `[skip] already measured`, so the scores silently describe the old reference."""
    import scripts.ab_taef2_bn_domain as ab

    launched = _ab_with_the_real_reference_worker(monkeypatch, _ENV_A)
    latent = _save_latent(tmp_path / "lat.safetensors", metadata)
    out = tmp_path / "out"
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    assert ab.main([*argv, *first]) == 0
    launched.clear()

    assert ab.main([*argv, *second]) == 0

    assert launched == ["vanilla_vae"]
    report = json.loads((out / "lat.report.json").read_text())
    assert report["rerun"] == {"vanilla_vae": reason}
    reference = report["units"]["vanilla_vae"]["reference"]
    assert {key: reference[key] for key in ("quantize", "source")} == new_reference


def test_a_staged_reference_built_another_way_is_measured_again(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a resume after a failed TAEF2 unit that keeps the staged 4-bit reference when the
    retry asks for bf16, and publishes it with the new run's TAEF2 units."""
    import scripts.ab_taef2_bn_domain as ab

    launched = _ab_with_the_real_reference_worker(monkeypatch, _ENV_A)
    latent = _save_latent(tmp_path / "lat.safetensors", None)
    out = tmp_path / "out"
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    _main_with_one_failing_unit(monkeypatch, argv, "bn_inverse")
    launched.clear()

    assert ab.main([*argv, "--reference-quantize", "bf16"]) == 0

    assert launched == ["vanilla_vae", "bn_inverse", "identity"]
    report = json.loads((out / "lat.report.json").read_text())
    assert report["rerun"]["vanilla_vae"] == "reference 4 -> bf16, full-model -> vae-only"
    assert report["units"]["vanilla_vae"]["reference"]["quantize"] is None


def _main_with_one_failing_unit(monkeypatch, argv: list[str], condition: str) -> None:
    """Run `ab.main(argv)` with `condition`'s worker exiting 70; expect the run to stop (exit 1)."""
    import subprocess

    import scripts.ab_taef2_bn_domain as ab

    real_run = ab.subprocess.run

    def _failing(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[cmd.index("--worker") + 1] == condition:
            return subprocess.CompletedProcess(cmd, 70)
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(ab.subprocess, "run", _failing)
    assert ab.main(argv) == 1
    monkeypatch.setattr(ab.subprocess, "run", real_run)


def test_a_resume_takes_the_published_reference_built_as_asked_over_a_stale_staged_one(
    tmp_path: Path, monkeypatch
) -> None:
    """Catches: a resume that keeps a staged reference built another way (here 4 bits) while
    `--out-dir` holds the reference this run asks for (bf16), and loads the reference model
    again for nothing."""
    import scripts.ab_taef2_bn_domain as ab

    launched = _ab_with_the_real_reference_worker(monkeypatch, _ENV_A)
    latent = _save_latent(tmp_path / "lat.safetensors", None)
    out = tmp_path / "out"
    argv = ["--latent", str(latent), "--out-dir", str(out), "--no-lpips"]
    bf16 = ["--reference-quantize", "bf16"]
    assert ab.main([*argv, *bf16]) == 0
    ab._unit_image_path(out, "lat", "identity").unlink()
    # The default 4-bit reference is decoded into staging, then the identity unit fails.
    _main_with_one_failing_unit(monkeypatch, argv, "identity")
    launched.clear()

    assert ab.main([*argv, *bf16]) == 0

    assert launched == ["identity"]
    report = json.loads((out / "lat.report.json").read_text())
    assert report["rerun"] == {"identity": "status 'failed'"}
    assert report["units"]["vanilla_vae"]["reference"]["quantize"] is None


@pytest.mark.parametrize(
    ("metadata", "first", "second"),
    [
        (None, [], []),
        (None, [], ["--reference-quantize", "4"]),
        # `--flux3-reference` never changes the FLUX.2 Klein reference, so it never re-runs it.
        (None, [], ["--flux3-reference", "full-model"]),
        (None, [], ["--flux3-reference", "vae-only"]),
        (None, ["--reference-quantize", "bf16"], ["--reference-quantize", "bf16"]),
        (_FLUX3_BF16, [], []),
        (_FLUX3_BF16, [], ["--flux3-reference", "vae-only"]),
        (_FLUX3_BF16, ["--flux3-reference", "full-model"], ["--flux3-reference", "full-model"]),
        (_FLUX3_8BIT, [], []),
        (_FLUX3_8BIT, [], ["--reference-quantize", "8"]),
    ],
)
def test_a_published_reference_built_as_asked_is_reused(
    tmp_path: Path,
    monkeypatch,
    metadata: dict[str, str] | None,
    first: list[str],
    second: list[str],
) -> None:
    """Catches: a reference check that disagrees with the worker about what a request builds
    (FLUX.2 Klein reading `--flux3-reference`, a default that differs from the worker's, bf16
    recorded as `null` read as missing), so every resume reloads the reference model."""
    import scripts.ab_taef2_bn_domain as ab

    launched = _ab_with_the_real_reference_worker(monkeypatch, _ENV_A)
    latent = _save_latent(tmp_path / "lat.safetensors", metadata)
    argv = ["--latent", str(latent), "--out-dir", str(tmp_path / "out"), "--no-lpips"]
    assert ab.main([*argv, *first]) == 0
    launched.clear()

    assert ab.main([*argv, *second]) == 0

    assert launched == []


def test_a_reference_the_latent_can_no_longer_name_is_measured_again(tmp_path: Path) -> None:
    """Catches: a reference check that swallows the refusal of a latent it cannot resolve and
    reuses the published reference instead of handing the latent to the worker to refuse."""
    import scripts.ab_taef2_bn_domain as ab

    latent = _save_latent(tmp_path / "k2.safetensors", {"variant": "krea-2-turbo"})
    sha = ab._sha256(latent)
    ab._unit_result_path(tmp_path, "k2", "vanilla_vae").write_text(
        json.dumps(
            {
                "status": "ok",
                "latent_sha256": sha,
                "reference": {"family": "flux2-klein", "quantize": 4, "source": "full-model"},
                "environment": dict(_ENV_A),
            }
        )
    )
    ab._unit_image_path(tmp_path, "k2", "vanilla_vae").write_bytes(b"png")
    request = ab._ReferenceRequest(latent=latent, reference_quantize=None, flux3_reference=None)

    reason = ab._rerun_reason(
        tmp_path, "k2", "vanilla_vae", latent_sha256=sha, current=dict(_ENV_A), reference=request
    )

    assert reason is not None
    assert "family" in reason
