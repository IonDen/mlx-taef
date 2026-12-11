"""Tests for the mflux integration (skipped if mflux not installed)."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

mflux = pytest.importorskip("mflux")

from mlx_taef.integrations.mflux import LivePreviewCallback, unpack_flux2_latent  # noqa: E402


def test_unpack_flux2_latent_shape() -> None:
    """Unpack from (1, lH*lW, 128) to (1, lH*2, lW*2, 32)."""
    latent_h = 32
    latent_w = 32
    packed = mx.zeros((1, latent_h * latent_w, 128))
    unpacked = unpack_flux2_latent(packed, latent_height=latent_h, latent_width=latent_w)
    assert unpacked.shape == (1, latent_h * 2, latent_w * 2, 32)


def test_unpack_flux2_latent_rejects_wrong_channel_count() -> None:
    packed = mx.zeros((1, 16, 64))  # 64 channels, should be 128
    with pytest.raises(ValueError, match="128-channel"):
        unpack_flux2_latent(packed, latent_height=4, latent_width=4)


def test_live_preview_callback_writes_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end with fake-shaped packed latent — proves the callback wires."""
    save_path = tmp_path / "preview.png"

    # Patch from_pretrained to avoid network — use the pre-baked decoder weights.
    from mlx_taef import TAEF2

    converted = Path(__file__).parent / "converted" / "taef2_decoder.safetensors"
    real_taef2 = TAEF2.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(lambda cls, **kw: real_taef2))

    cb = LivePreviewCallback(
        variant="taef2",
        every=1,
        save_to=save_path,
        latent_height=32,
        latent_width=32,
    )
    fake_packed = mx.random.normal((1, 32 * 32, 128))
    cb.call_in_loop(t=0, seed=0, prompt="", latents=fake_packed, config=None, time_steps=None)
    assert save_path.exists()
    assert save_path.stat().st_size > 100  # not an empty file


def test_flux2_klein_generate_image_has_no_callbacks_kwarg() -> None:
    """Doc-shape guard: ensure README/manual examples match installed mflux API."""
    import inspect

    from mflux.models.flux2 import Flux2Klein

    sig = inspect.signature(Flux2Klein.generate_image)
    assert "callbacks" not in sig.parameters, (
        "If mflux added a callbacks kwarg, update the README to use it directly."
    )
    doc = LivePreviewCallback.__doc__ or ""
    assert "callbacks.register" in doc
    assert "generate_image(callbacks=" not in doc
    assert "memory" in doc.lower()
    assert "I/O" in doc


def test_unpack_with_bn_stats_differs_from_identity_bn() -> None:
    """Non-trivial BN stats should change the output values."""
    latent_h = 4
    latent_w = 4
    packed = mx.ones((1, latent_h * latent_w, 128))
    out_identity = unpack_flux2_latent(packed, latent_height=latent_h, latent_width=latent_w)

    bn_mean = mx.ones(128) * 2.0
    bn_var = mx.ones(128) * 4.0  # std = 2.0 (approx)
    out_with_bn = unpack_flux2_latent(
        packed,
        latent_height=latent_h,
        latent_width=latent_w,
        bn_mean=bn_mean,
        bn_var=bn_var,
    )
    assert not np.allclose(np.array(out_identity), np.array(out_with_bn))


def test_live_preview_callback_stores_passed_flux_instance(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    sentinel = object()
    cb = LivePreviewCallback(flux=sentinel, variant="taef2", save_to="/tmp/preview.png")
    assert cb.flux is sentinel


def test_resolved_bn_is_explicit_when_kwargs_passed(offline_taef2: object) -> None:
    import mlx.core as mx

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(
        variant="taef2",
        save_to="/tmp/preview.png",
        bn_mean=mx.ones(128),
        bn_var=mx.ones(128),
    )
    assert cb.resolved_bn == "explicit"


def test_resolved_bn_is_none_when_no_bn_and_no_flux(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", save_to="/tmp/preview.png")
    assert cb.resolved_bn == "none"
    assert cb.flux is None


def test_taef2_auto_bn_without_flux_warns(offline_taef2: object, caplog) -> None:
    import logging

    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        cb = LivePreviewCallback(variant="taef2", auto_bn=True, save_to="/tmp/preview.png")

    assert cb.resolved_bn == "none"
    assert any("no flux instance" in message for message in caplog.messages)


@dataclass
class _FakeBN:
    """Minimal real-shape stand-in for mflux Flux2VAE.bn.

    Not a Mock — uses actual attribute names so the auto-extraction code
    exercises real getattr() lookups."""

    running_mean: mx.array
    running_var: mx.array
    eps: float


@dataclass
class _FakeVAE:
    bn: _FakeBN


@dataclass
class _FakeFlux:
    vae: _FakeVAE


def _build_fake_flux_with_nontrivial_bn() -> _FakeFlux:
    return _FakeFlux(
        vae=_FakeVAE(
            bn=_FakeBN(
                running_mean=mx.ones(128) * 2.0,
                running_var=mx.ones(128) * 4.0,
                eps=1e-5,
            ),
        ),
    )


def test_default_taef2_with_flux_decodes_the_normalized_latent(offline_taef2: object) -> None:
    """TAEF2 is distilled on the normalized latent mflux hands the callback.

    Catches: the default still extracting the VAE statistics and applying the batch-norm inverse,
    which measurably lowers fidelity against the full VAE.
    """
    cb = LivePreviewCallback(
        flux=_build_fake_flux_with_nontrivial_bn(), variant="taef2", save_to="/tmp/preview.png"
    )
    assert cb.auto_bn is False
    assert cb.resolved_bn == "none"
    assert cb.bn_mean is None
    assert cb.bn_var is None


def test_default_taef2_identity_path_logs_no_warning(offline_taef2: object, caplog) -> None:
    """Catches: the old "previews may be color-shifted" warning firing on the correct path."""
    import logging

    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/preview.png")
        LivePreviewCallback(
            flux=_build_fake_flux_with_nontrivial_bn(), variant="taef2", save_to="/tmp/preview.png"
        )

    assert caplog.messages == []


@pytest.mark.parametrize("opt_in", ["auto", "explicit"])
def test_opting_into_the_bn_inverse_warns_about_fidelity(
    offline_taef2: object, caplog, opt_in: str
) -> None:
    """Catches: a caller silently opting in to the lower-fidelity domain, or the warning quoting
    its SSIM figures without the model they were measured on, so a FLUX 3 run reads a FLUX.2
    Klein figure as its own."""
    import logging

    kwargs: dict[str, object] = (
        {"flux": _build_fake_flux_with_nontrivial_bn(), "auto_bn": True}
        if opt_in == "auto"
        else {"bn_mean": mx.ones(128), "bn_var": mx.ones(128)}
    )
    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        cb = LivePreviewCallback(variant="taef2", save_to="/tmp/preview.png", **kwargs)

    assert cb.resolved_bn == opt_in
    fidelity_warnings = [m for m in caplog.messages if "lower fidelity" in m]
    assert len(fidelity_warnings) == 1
    assert "SSIM 0.59 vs 0.92 on a 512x512 FLUX.2 Klein base 4B latent" in fidelity_warnings[0]


def test_explicit_bn_stats_on_a_non_taef2_variant_do_not_claim_a_fidelity_cost(
    caplog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the FLUX.2 unpack reads the statistics, so the fidelity warning is false elsewhere.

    Catches: `variant="taef1"` with bn_mean/bn_var logging that a batch-norm inverse is being
    applied before TAEF2 when nothing is applied at all.
    """
    import logging

    from mlx_taef import TAEF1

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real = TAEF1.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF1, "from_pretrained", classmethod(lambda cls, **kw: real))

    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        LivePreviewCallback(
            variant="taef1", save_to="/tmp/preview.png", bn_mean=mx.ones(128), bn_var=mx.ones(128)
        )

    assert [m for m in caplog.messages if "lower fidelity" in m] == []


def test_flux2_bn_inverse_path_matches_mflux_own_denormalize_then_unpatchify() -> None:
    """The opt-in path must be the full VAE's own input transform, in the VAE's order.

    Catches: applying the inverse after the unpatchify (wrong channel statistics per element) or
    with std and mean swapped, which would make the measured A/B compare against a strawman.
    """
    from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    lh, lw, eps = 2, 3, 1e-4
    packed = mx.arange(lh * lw * 128).reshape(1, lh * lw, 128).astype(mx.float32) / 50.0
    bn_mean = mx.arange(128).astype(mx.float32) / 64.0 - 1.0
    bn_var = mx.arange(128).astype(mx.float32) / 32.0 + 2.0

    nchw = Flux2LatentCreator.unpack_latents(packed, lh * 16, lw * 16)
    denorm = nchw * mx.sqrt(bn_var.reshape(1, -1, 1, 1) + eps) + bn_mean.reshape(1, -1, 1, 1)
    expected = mx.transpose(Flux2VAE._unpatchify_latents(denorm), (0, 2, 3, 1))

    ours = unpack_flux2_latent(
        packed, latent_height=lh, latent_width=lw, bn_mean=bn_mean, bn_var=bn_var, bn_eps=eps
    )
    assert np.array_equal(np.array(ours), np.array(expected))


def test_auto_bn_resolved_auto_when_flux_has_bn_for_taef2(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _build_fake_flux_with_nontrivial_bn()
    cb = LivePreviewCallback(flux=flux, auto_bn=True, variant="taef2", save_to="/tmp/preview.png")
    assert cb.resolved_bn == "auto"
    assert cb.bn_mean is not None
    assert cb.bn_var is not None
    assert float(mx.max(cb.bn_mean - flux.vae.bn.running_mean)) == 0.0
    assert float(mx.max(cb.bn_var - flux.vae.bn.running_var)) == 0.0


def test_auto_bn_changes_decoded_output_vs_identity_bn(offline_taef2: object) -> None:
    """Behavioral test: callback constructed with flux=fake (auto path) produces different
    decoder output than callback with no flux (identity-BN path).

    Exercises construct → _try_extract_bn → callback.bn_mean/var → unpack. (The call_in_loop
    dispatch that forwards bn into the UnpackContext is covered by a separate spy-based test.)
    """
    from mlx_taef.integrations.mflux import LivePreviewCallback, unpack_flux2_latent

    flux = _build_fake_flux_with_nontrivial_bn()
    cb_auto = LivePreviewCallback(
        flux=flux, auto_bn=True, variant="taef2", save_to="/tmp/preview_auto.png"
    )
    cb_none = LivePreviewCallback(variant="taef2", save_to="/tmp/preview_none.png")

    assert cb_auto.resolved_bn == "auto"
    assert cb_none.resolved_bn == "none"

    latent_h = 4
    latent_w = 4
    packed = mx.ones((1, latent_h * latent_w, 128))

    out_auto = unpack_flux2_latent(
        packed,
        latent_height=latent_h,
        latent_width=latent_w,
        bn_mean=cb_auto.bn_mean,
        bn_var=cb_auto.bn_var,
    )
    out_none = unpack_flux2_latent(
        packed,
        latent_height=latent_h,
        latent_width=latent_w,
        bn_mean=cb_none.bn_mean,  # None → identity BN
        bn_var=cb_none.bn_var,  # None → identity BN
    )

    assert not np.allclose(np.array(out_auto), np.array(out_none))


def test_explicit_kwargs_win_over_auto_bn(offline_taef2: object) -> None:
    """When user passes bn_mean + bn_var AND auto_bn=True, explicit wins.
    resolved_bn reports "explicit"."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _build_fake_flux_with_nontrivial_bn()
    user_mean = mx.ones(128) * 99.0
    user_var = mx.ones(128) * 99.0
    cb = LivePreviewCallback(
        flux=flux,
        auto_bn=True,
        variant="taef2",
        save_to="/tmp/preview.png",
        bn_mean=user_mean,
        bn_var=user_var,
    )
    assert cb.resolved_bn == "explicit"
    assert float(mx.max(cb.bn_mean - user_mean)) == 0.0


def test_auto_bn_off_when_kwarg_false(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _build_fake_flux_with_nontrivial_bn()
    cb = LivePreviewCallback(
        flux=flux,
        variant="taef2",
        save_to="/tmp/preview.png",
        auto_bn=False,
    )
    assert cb.resolved_bn == "none"
    assert cb.bn_mean is None
    assert cb.bn_var is None


def test_auto_bn_resolved_none_when_flux_missing_vae(offline_taef2: object, caplog) -> None:
    """flux without .vae attribute: warn + fall back to identity BN."""
    import logging

    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux_without_vae = object()
    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        cb = LivePreviewCallback(
            flux=flux_without_vae,
            auto_bn=True,
            variant="taef2",
            save_to="/tmp/preview.png",
        )
    assert cb.resolved_bn == "none"
    assert cb.bn_mean is None
    assert any("auto_bn" in message for message in caplog.messages)


def test_auto_bn_resolved_none_when_variant_not_taef2(monkeypatch: pytest.MonkeyPatch) -> None:
    """auto-bn is a no-op for non-taef2 variants."""
    from mlx_taef import TAEF1
    from mlx_taef.integrations.mflux import LivePreviewCallback

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_taef1 = TAEF1.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF1, "from_pretrained", classmethod(lambda cls, **kw: real_taef1))

    flux = _build_fake_flux_with_nontrivial_bn()
    cb = LivePreviewCallback(flux=flux, auto_bn=True, variant="taef1", save_to="/tmp/preview.png")
    assert cb.resolved_bn == "none"
    assert cb.bn_mean is None


def test_auto_bn_noop_logs_for_non_taef2(caplog, monkeypatch: pytest.MonkeyPatch) -> None:
    """auto_bn=True + flux + variant!='taef2' is a silent no-op today; it should log."""
    import logging

    from mlx_taef import TAEF1
    from mlx_taef.integrations.mflux import LivePreviewCallback

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_taef1 = TAEF1.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF1, "from_pretrained", classmethod(lambda cls, **kw: real_taef1))

    flux = _build_fake_flux_with_nontrivial_bn()
    with caplog.at_level(logging.INFO, logger="mlx_taef"):
        cb = LivePreviewCallback(
            flux=flux, variant="taef1", auto_bn=True, save_to="/tmp/preview.png"
        )
    assert cb.resolved_bn == "none"
    # Use caplog.messages (already-formatted strings); LogRecord.message is only set after
    # formatting and is not guaranteed populated across pytest versions.
    assert any("auto_bn" in m and "taef1" in m for m in caplog.messages)


def _in_loop_subscribers(registry: object) -> list:
    """Return the in-loop subscriber list from a mflux CallbackRegistry.

    mflux 0.17 exposes `in_loop` (the list) and `in_loop_callbacks` (a method
    returning it). Older/newer versions may flip these; handle both shapes."""
    if hasattr(registry, "in_loop") and isinstance(registry.in_loop, list):
        return list(registry.in_loop)
    attr = getattr(registry, "in_loop_callbacks", None)
    if callable(attr):
        return list(attr())
    if isinstance(attr, list):
        return list(attr)
    raise AssertionError(
        "CallbackRegistry has no recognizable in-loop subscriber list "
        "(checked .in_loop and .in_loop_callbacks)"
    )


def test_zimage_callback_writes_png_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Z-Image reuses TAEF1 weights, so this runs fully offline on the committed taef1 file."""
    from mlx_taef import ZImage

    save_path = tmp_path / "preview.png"
    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_zimage = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real_zimage))

    cb = LivePreviewCallback(
        variant="zimage", every=1, save_to=save_path, latent_height=8, latent_width=8
    )
    fake_latent = mx.random.normal((16, 1, 8, 8))  # mflux Z-Image in-loop shape
    cb.call_in_loop(t=0, seed=0, prompt="", latents=fake_latent, config=None, time_steps=None)
    assert save_path.exists()
    assert save_path.stat().st_size > 100


def test_zimage_callback_logs_when_explicit_latent_dims_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """zimage is an unpacked-binding variant (packed_latent_downscale=None): the unpack
    reads dims from the latent's own shape, so explicit latent_height/latent_width are
    silently ignored today even though the docstring advertises the override. Passing
    both on an unpacked variant must log once so the no-op is observable."""
    import logging

    from mlx_taef import ZImage

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_zimage = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real_zimage))

    with caplog.at_level(logging.INFO, logger="mlx_taef"):
        LivePreviewCallback(
            variant="zimage", every=1, save_to=tmp_path / "p.png", latent_height=8, latent_width=8
        )
    assert any(
        "latent_height" in m and "latent_width" in m and "zimage" in m for m in caplog.messages
    )


def test_zimage_callback_no_ignored_dims_log_when_dims_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """No latent_height/latent_width passed -> nothing is being silently ignored, so the
    info log added for the explicit-dims case must not fire."""
    import logging

    from mlx_taef import ZImage

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_zimage = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real_zimage))

    with caplog.at_level(logging.INFO, logger="mlx_taef"):
        LivePreviewCallback(variant="zimage", every=1, save_to=tmp_path / "p.png")
    assert not any("latent_height" in m and "ignored" in m for m in caplog.messages)


def test_zimage_callback_rejects_packed_flux_latent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behavioral routing: the zimage callback dispatches through unpack_zimage_latent, which
    rejects a packed (1, N, 64) FLUX.1 latent — proving it is NOT wired to a flux unpack."""
    from mlx_taef import ZImage

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_zimage = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real_zimage))

    cb = LivePreviewCallback(
        variant="zimage",
        save_to=tmp_path / "p.png",
        latent_height=8,
        latent_width=8,
        on_error="raise",
    )
    packed_flux = mx.zeros((1, 64, 64))  # ndim 3 -> unpack_zimage_latent must reject
    with pytest.raises(ValueError, match=r"16, 1, h, w"):
        cb.call_in_loop(t=0, seed=0, prompt="", latents=packed_flux, config=None, time_steps=None)


def test_callback_rejects_unknown_variant() -> None:
    with pytest.raises(ValueError, match="variant must be"):
        LivePreviewCallback(variant="not-a-variant", save_to="/tmp/x.png")


@dataclass
class _FakeConfig:
    """Minimal stand-in for mflux Config — exposes .height/.width like the real one."""

    height: int
    width: int


@pytest.fixture
def offline_taef2(monkeypatch: pytest.MonkeyPatch) -> object:
    """Patch TAEF2.from_pretrained to the committed decoder weights so any
    LivePreviewCallback(variant="taef2") construction stays OFFLINE (no HF download).

    Every new taef2-constructing test in this plan must request this fixture — uncached
    `from_pretrained` downloads + converts from HF (`get_or_convert`), which would violate
    the bare-pytest-is-offline gate (Finding 4)."""
    from mlx_taef import TAEF2

    converted = Path(__file__).parent / "converted" / "taef2_decoder.safetensors"
    real_taef2 = TAEF2.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(lambda cls, **kw: real_taef2))
    return real_taef2


def test_partial_latent_dims_rejected_height_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """All-or-nothing: passing exactly one dim is a footgun — reject at construction.
    The guard must raise BEFORE model load: we patch from_pretrained to BLOW UP if reached,
    so a misplaced guard reds with AssertionError instead of silently passing on a warm cache
    (a plain pytest.raises(ValueError) can't tell 'raised before load' from 'raised after')."""
    from mlx_taef import TAEF2
    from mlx_taef.integrations.mflux import LivePreviewCallback

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("from_pretrained reached — the all-or-nothing guard is misplaced")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    with pytest.raises(ValueError, match="together"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/p.png", latent_height=32)


def test_partial_latent_dims_rejected_width_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_taef import TAEF2
    from mlx_taef.integrations.mflux import LivePreviewCallback

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("from_pretrained reached — the all-or-nothing guard is misplaced")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    with pytest.raises(ValueError, match="together"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/p.png", latent_width=32)


def test_resolve_latent_dims_explicit_wins() -> None:
    from mlx_taef.integrations.mflux import _resolve_latent_dims

    cfg = _FakeConfig(height=1024, width=1024)
    # Explicit dims are returned untouched even when a config is present.
    assert _resolve_latent_dims(7, 9, cfg, 16) == (7, 9)


def test_resolve_latent_dims_derives_from_config_square() -> None:
    from mlx_taef.integrations.mflux import _resolve_latent_dims

    cfg = _FakeConfig(height=512, width=512)
    assert _resolve_latent_dims(None, None, cfg, 16) == (32, 32)


def test_resolve_latent_dims_derives_from_config_nonsquare() -> None:
    from mlx_taef.integrations.mflux import _resolve_latent_dims

    cfg = _FakeConfig(height=768, width=512)
    assert _resolve_latent_dims(None, None, cfg, 16) == (48, 32)


def test_resolve_latent_dims_raises_without_dims_or_config() -> None:
    from mlx_taef.integrations.mflux import _resolve_latent_dims

    with pytest.raises(ValueError, match="latent_height"):
        _resolve_latent_dims(None, None, None, 16)


def test_resolve_latent_dims_against_real_mflux_config() -> None:
    """Pin the duck-type to the REAL mflux Config (not just _FakeConfig), so a future mflux
    Config API change (e.g. the 0.18 bump) reddens this rather than passing on a stale fake.
    Config construction is pure Python (no network); verified offline."""
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig

    from mlx_taef.integrations.mflux import _resolve_latent_dims

    cfg = Config(model_config=ModelConfig.flux2_klein_base_4b(), height=64, width=128)
    # mflux forces multiples of 16; lh = 64//16 = 4, lw = 128//16 = 8 (matches cfg.image_seq_len=32).
    assert cfg.image_seq_len == 4 * 8
    assert _resolve_latent_dims(None, None, cfg, 16) == (4, 8)


def test_call_before_loop_accepts_mflux_0_19_control_images(offline_taef2: object) -> None:
    """mflux 0.19.0 added `control_images` (Z-Image ControlNet) to the BeforeLoopCallback
    protocol and its GenerationContext passes it to EVERY subscriber as a keyword argument —
    a callback without the parameter dies with TypeError before the first denoise step.
    Two checks: the keyword call must not raise, AND `control_images` must be an explicitly
    named parameter (mflux's `BeforeLoopCallback` Protocol declares it by name — the `**`
    catch-all is for keywords mflux has not invented yet, not a substitute for the declared
    ones). The one-line bug the second check catches: dropping the named `control_images`
    parameter while leaving the catch-all, which the call alone cannot distinguish."""
    import inspect

    import mlx.core as mx

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2")
    params = inspect.signature(cb.call_before_loop).parameters
    assert "control_images" in params
    assert params["control_images"].default is None
    cb.call_before_loop(
        seed=1,
        prompt="p",
        latents=mx.zeros((1, 4, 128)),
        config=None,
        canny_image=None,
        depth_image=None,
        control_images=None,
    )
    assert cb.saved_paths == []


def test_call_before_loop_tolerates_future_hook_kwargs(offline_taef2: object) -> None:
    """mflux grows the before-loop hook by one keyword per new conditioning family
    (canny_image, depth_image, then control_images in 0.19). Unknown extra keywords must be
    absorbed, not fatal, so the next addition doesn't break every registered preview again.
    The one-line bug this catches: removing the `**` catch-all from `call_before_loop`."""
    import mlx.core as mx

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2")
    cb.call_before_loop(
        seed=1,
        prompt="p",
        latents=mx.zeros((1, 4, 128)),
        config=None,
        some_future_conditioning_image=object(),
    )
    assert cb.saved_paths == []


def test_live_preview_survives_real_mflux_before_loop_dispatch(offline_taef2: object) -> None:
    """Drive the REAL installed mflux GenerationContext.before_loop over a real CallbackRegistry
    with our callback registered, so the dispatcher's actual keyword set (whatever this mflux
    version passes) is exercised — not a hand-written call that could lag behind mflux.
    Pure Python, no model load, no network. This is the call that raised
    `TypeError: unexpected keyword argument 'control_images'` before the callback accepted it;
    the named-parameter assertion in `test_call_before_loop_accepts_mflux_0_19_control_images`
    guards the declared keyword independently of the installed dispatcher."""
    import mlx.core as mx
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.callbacks.generation_context import GenerationContext
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2")
    cb._iter = 3  # a stale cadence from a previous generation must be reset by the hook
    registry = CallbackRegistry()
    registry.register(cb)
    cfg = Config(model_config=ModelConfig.flux2_klein_base_4b(), height=64, width=64)
    ctx = GenerationContext(registry, 42, "p", cfg)

    ctx.before_loop(mx.zeros((1, 16, 128)))

    assert cb._iter == 0


def test_binding_packed_latent_downscale_values() -> None:
    from mlx_taef.kernels import KERNELS

    assert KERNELS["taef1"].integration.packed_latent_downscale == 16
    assert KERNELS["taef2"].integration.packed_latent_downscale == 16
    # Z-Image's in-loop latent is not packed — None means "skip config-derived resolution".
    assert KERNELS["zimage"].integration.packed_latent_downscale is None


def test_live_preview_auto_resolves_dims_end_to_end(tmp_path: Path, offline_taef2: object) -> None:
    """latent_height=None (the new default) -> dims derived from the Config at fire time.

    STRONG oracle: the decoded image's pixel size equals the config's image size IFF the dims
    resolved correctly. For taef2, lh = h//16, the unpack doubles to lh*2, then TAEF2 upsamples
    8x, so image_height = lh*16 = config.height. A wrong divisor (or a height/width swap) yields
    a wrong-sized image. Non-square 64x128 also catches an axis swap. Deterministic latent (mx.zeros)
    so no seed is needed (the oracle is size, not pixels)."""
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    save_path = tmp_path / "preview.png"
    cb = LivePreviewCallback(variant="taef2", every=1, save_to=save_path)  # no latent dims
    assert cb.latent_height is None  # auto mode
    assert cb.latent_width is None  # auto mode

    cfg = _FakeConfig(height=64, width=128)  # downscale 16 -> lh=4, lw=8 (small + fast)
    packed = mx.zeros((1, 4 * 8, 128))
    cb.call_in_loop(t=0, seed=0, prompt="", latents=packed, config=cfg, time_steps=None)
    assert save_path.exists()
    # PIL .size is (width, height); a correct resolve gives the config's image size.
    assert Image.open(save_path).size == (128, 64)


def test_zimage_callback_auto_dims_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Z-Image's binding has packed_latent_downscale=None, so the auto path must NOT call
    _resolve_latent_dims and must NOT raise on config=None — the unpack reads dims from the
    latent's own shape. Proves the new auto-resolution code doesn't break the unpacked path."""
    from mlx_taef import ZImage
    from mlx_taef.integrations.mflux import LivePreviewCallback

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real_zimage = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real_zimage))

    save_path = tmp_path / "preview.png"
    cb = LivePreviewCallback(variant="zimage", every=1, save_to=save_path)  # no latent dims
    assert cb.latent_height is None
    assert cb.latent_width is None
    assert cb._packed_downscale is None  # zimage skips config-derived resolution

    fake_latent = mx.zeros((16, 1, 8, 8))  # mflux Z-Image in-loop shape
    # config=None must be safe here (no resolution happens for the unpacked path).
    cb.call_in_loop(t=0, seed=0, prompt="", latents=fake_latent, config=None, time_steps=None)
    assert save_path.exists()
    assert save_path.stat().st_size > 100


def test_auto_bn_extracts_and_stores_eps(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _build_fake_flux_with_nontrivial_bn()  # _FakeBN(eps=1e-5)
    cb = LivePreviewCallback(flux=flux, auto_bn=True, variant="taef2", save_to="/tmp/preview.png")
    assert cb.resolved_bn == "auto"
    assert cb.bn_eps == 1e-5


def test_bn_eps_defaults_to_1e_4_without_flux(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", save_to="/tmp/preview.png")
    assert cb.bn_eps == 1e-4


def test_explicit_bn_eps_is_stored(offline_taef2: object) -> None:
    cb = LivePreviewCallback(
        variant="taef2",
        save_to="/tmp/preview.png",
        bn_mean=mx.ones(128),
        bn_var=mx.ones(128),
        bn_eps=2e-5,
    )

    assert cb.bn_eps == 2e-5


def test_auto_bn_with_bn_missing_eps_falls_back_to_default(offline_taef2: object) -> None:
    """bn exposes running_mean/var but NO `eps` attribute: resolved_bn stays 'auto' (mean+var
    present) and bn_eps falls back to the 1e-4 default. Pins the asymmetric path where eps is
    absent but mean/var are not — otherwise an untested silent fallback."""
    from dataclasses import dataclass

    from mlx_taef.integrations.mflux import LivePreviewCallback

    @dataclass
    class _BNNoEps:  # real-shape stand-in WITHOUT an eps attribute
        running_mean: mx.array
        running_var: mx.array

    @dataclass
    class _VAE:
        bn: object

    @dataclass
    class _Flux:
        vae: object

    flux = _Flux(vae=_VAE(bn=_BNNoEps(running_mean=mx.ones(128), running_var=mx.ones(128))))
    cb = LivePreviewCallback(flux=flux, auto_bn=True, variant="taef2", save_to="/tmp/preview.png")
    assert cb.resolved_bn == "auto"  # mean + var present
    assert cb.bn_eps == 1e-4  # eps absent -> documented fallback


def test_call_in_loop_forwards_bn_eps_and_auto_dims_into_unpack_context(
    tmp_path: Path, offline_taef2: object
) -> None:
    """Storage alone is not enough (Finding 3): prove call_in_loop actually builds the
    UnpackContext with the stored bn_eps AND the auto-resolved dims. A spy binding captures
    the ctx; a stub model avoids running the real decoder."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _build_fake_flux_with_nontrivial_bn()  # eps=1e-5
    cb = LivePreviewCallback(  # auto dims
        flux=flux, auto_bn=True, variant="taef2", save_to=tmp_path / "p.png"
    )
    assert cb.bn_eps == 1e-5  # extracted at construction
    assert cb._packed_downscale == 16  # read from the real taef2 binding

    captured: dict[str, object] = {}

    class _SpyBinding:
        # `unpack` is a stored callable, matching the real MfluxBinding.unpack FIELD
        # (Callable[[mx.array, UnpackContext], mx.array]) — NOT a bound method — so
        # binding.unpack(latents, ctx) passes exactly two args, faithful to the real dispatch.
        def __init__(self) -> None:
            def _capture(latents: mx.array, ctx: object) -> mx.array:
                captured["bn_eps"] = ctx.bn_eps
                captured["lh"] = ctx.latent_height
                captured["lw"] = ctx.latent_width
                return mx.zeros((1, 8, 8, 32))

            self.unpack = _capture

    class _SpyKernel:
        name = "taef2"
        integration = _SpyBinding()

    class _SpyModel:
        _kernel = _SpyKernel()

        def decode_image(self, x: mx.array) -> mx.array:
            return mx.zeros((1, 8, 8, 3), dtype=mx.uint8)

    cb.model = _SpyModel()  # type: ignore[assignment]  # swap in the spy for the fire path
    cfg = _FakeConfig(height=64, width=128)  # downscale 16 -> lh=4, lw=8
    packed = mx.zeros((1, 4 * 8, 128))
    cb.call_in_loop(t=0, seed=0, prompt="", latents=packed, config=cfg, time_steps=None)

    assert captured["bn_eps"] == 1e-5  # forwarded, not just stored
    assert (captured["lh"], captured["lw"]) == (4, 8)  # auto-resolved dims reached the ctx


def test_live_preview_callback_and_mlx_teacache_coexist_on_real_registry(
    offline_taef2: object,
) -> None:
    """Both wrappers must coexist on the same mflux CallbackRegistry.
    The failure mode being asserted is callback-hook collision; mocks
    would hide it, so we use the real registry."""
    pytest.importorskip("mlx_teacache")

    from mflux.callbacks.callback_registry import CallbackRegistry

    from mlx_taef.integrations.mflux import LivePreviewCallback

    registry = CallbackRegistry()
    initial = _in_loop_subscribers(registry)

    # Build the LivePreviewCallback first (no flux instance needed for registry test)
    preview = LivePreviewCallback(variant="taef2", save_to="/tmp/preview.png")
    registry.register(preview)

    # mlx_teacache exposes a Handle that registers its own GenerationContextCallback;
    # the registration happens inside apply_teacache, which requires a flux instance.
    # We can't construct a real flux instance here without heavy model loads, so we
    # test the leaner property: the registry itself accepts arbitrary callback objects
    # without complaining about preview already being registered.
    class _FakeTeaCacheCallback:
        def __init__(self) -> None:
            self.called = 0

        def call_in_loop(self, *args: object, **kwargs: object) -> None:
            self.called += 1

    teacache_cb = _FakeTeaCacheCallback()
    registry.register(teacache_cb)

    # Both subscribers should be in the in-loop dispatch list.
    after = _in_loop_subscribers(registry)
    new_subscribers = [s for s in after if s not in initial]
    assert preview in new_subscribers
    assert teacache_cb in new_subscribers


def test_readme_mflux_snippet_uses_valid_flux2klein_construction() -> None:
    """H1 regression guard: the README 'mflux live previews' snippet must construct
    Flux2Klein via the installed-mflux API, not the nonexistent Flux2Klein.from_pretrained.
    Reads the shipped README so a future edit reintroducing the broken call reddens."""
    readme = Path(__file__).resolve().parent.parent / "README.md"
    if not readme.exists():  # tests run in-repo only; the sdist ships no README beside tests
        pytest.skip("README.md not present next to the test tree")
    text = readme.read_text()
    assert "Flux2Klein.from_pretrained" not in text, (
        "README uses Flux2Klein.from_pretrained, which does not exist in mflux; use "
        "Flux2Klein(quantize=..., model_config=ModelConfig.flux2_klein_base_4b())."
    )


def test_flux2klein_construction_shape_matches_installed_mflux() -> None:
    """Doc-shape guard: the README/example construct Flux2Klein(quantize=..., model_config=...).
    Pin those parameters against installed mflux so a rename/removal reddens here instead of in a
    user's copy-paste. Signature-only (no construction) — constructing downloads the 4B weights."""
    import inspect

    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2 import Flux2Klein

    params = inspect.signature(Flux2Klein.__init__).parameters
    assert "quantize" in params, "mflux Flux2Klein no longer accepts quantize=; update README"
    assert "model_config" in params, (
        "mflux Flux2Klein no longer accepts model_config=; update README"
    )
    assert callable(ModelConfig.flux2_klein_base_4b), "ModelConfig.flux2_klein_base_4b missing"


def test_every_zero_rejected_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """every must be >= 1: idx % every would ZeroDivisionError mid-generation otherwise.
    The guard must fire BEFORE model load — patch from_pretrained to blow up if reached."""
    from mlx_taef import TAEF2
    from mlx_taef.integrations.mflux import LivePreviewCallback

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("from_pretrained reached — the every guard is misplaced")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    with pytest.raises(ValueError, match="every"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/p.png", every=0)


def test_bn_mean_without_var_rejected(offline_taef2: object) -> None:
    """BN stats are all-or-nothing: passing only bn_mean silently produced identity-BN
    previews. Reject the half-pair at construction."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    with pytest.raises(ValueError, match="bn_mean and bn_var"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/p.png", bn_mean=mx.ones(128))


def test_bn_var_without_mean_rejected(offline_taef2: object) -> None:
    from mlx_taef.integrations.mflux import LivePreviewCallback

    with pytest.raises(ValueError, match="bn_mean and bn_var"):
        LivePreviewCallback(variant="taef2", save_to="/tmp/p.png", bn_var=mx.ones(128))


@pytest.mark.parametrize(
    ("bn_mean", "bn_var"),
    [(mx.ones(128), None), (None, mx.ones(128))],
)
def test_unpack_wrapper_rejects_half_bn_pair(
    bn_mean: mx.array | None, bn_var: mx.array | None
) -> None:
    with pytest.raises(ValueError, match="bn_mean and bn_var"):
        unpack_flux2_latent(
            mx.zeros((1, 1, 128)),
            latent_height=1,
            latent_width=1,
            bn_mean=bn_mean,
            bn_var=bn_var,
        )


def test_on_error_rejects_unknown_policy_before_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_taef import TAEF2

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("model load reached before policy validation")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    with pytest.raises(ValueError, match="on_error"):
        LivePreviewCallback(on_error="ignore", variant="taef2")  # type: ignore[arg-type]


def test_default_error_policy_warns_once_and_disables_current_generation(
    offline_taef2: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    import logging

    cb = LivePreviewCallback(
        variant="taef2", save_to=tmp_path / "p.png", latent_height=1, latent_width=1
    )
    saves = 0

    def _fail_save(image: mx.array, target: Path) -> None:
        nonlocal saves
        saves += 1
        raise OSError("disk full")

    monkeypatch.setattr(cb, "_save_image", _fail_save)
    packed = mx.zeros((1, 1, 128))
    with caplog.at_level(logging.WARNING, logger="mlx_taef"):
        cb.call_in_loop(0, 0, "", packed, None, None)
        cb.call_in_loop(0, 0, "", packed, None, None)

    assert saves == 1
    assert cb._disabled is True
    assert sum("disk full" in message for message in caplog.messages) == 1


def test_strict_error_policy_propagates_runtime_failure(
    offline_taef2: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cb = LivePreviewCallback(
        variant="taef2",
        save_to=tmp_path / "p.png",
        latent_height=1,
        latent_width=1,
        on_error="raise",
    )

    def _fail_save(image: mx.array, target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cb, "_save_image", _fail_save)
    with pytest.raises(OSError, match="disk full"):
        cb.call_in_loop(0, 0, "", mx.zeros((1, 1, 128)), None, None)


def _failing_graph(shape: tuple[int, ...], dtype: mx.Dtype = mx.float32) -> mx.array:
    """A real lazy array whose evaluation fails: it slices a 2**60-element buffer, which the
    allocator refuses before taking any memory. `mx.eval` raises RuntimeError on it; reading
    it through NumPy's buffer protocol aborts the whole process instead."""
    size = 1
    for dim in shape:
        size *= dim
    return mx.zeros((2**30, 2**30), dtype=dtype)[0, :size].reshape(shape)


# Runs in a child process: if the decode's failure reaches NumPy unevaluated, the process
# aborts, and the parent sees that as an exit code instead of losing the test runner.
_DECODE_FAILURE_CHILD = """
import json, logging, sys
from pathlib import Path

import mlx.core as mx
from mlx_taef import TAEF2
from mlx_taef.integrations.mflux import LivePreviewCallback

converted, save_to, on_error = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
model = TAEF2.from_pretrained_local(converted)
TAEF2.from_pretrained = classmethod(lambda cls, **kw: model)
warnings = []
handler = logging.Handler()
handler.emit = lambda record: warnings.append(record.getMessage())
logging.getLogger("mlx_taef").addHandler(handler)

cb = LivePreviewCallback(
    variant="taef2", every=1, save_to=save_to, latent_height=1, latent_width=1,
    on_error=on_error,
)
# A decoded 2x2 RGB frame whose graph fails on evaluation (a 2**60-byte buffer).
cb.model.decode_image = lambda latents: (
    mx.zeros((2**30, 2**30), dtype=mx.uint8)[0, :12].reshape(1, 2, 2, 3)
)
raised = None
try:
    cb.call_in_loop(0, 0, "", mx.zeros((1, 1, 128)), None, None)
except RuntimeError as e:
    raised = str(e)
print(json.dumps({"raised": raised, "disabled": cb._disabled, "warnings": warnings}))
"""


def _run_decode_failure(tmp_path: Path, on_error: str) -> dict[str, object]:
    converted = Path(__file__).parent / "converted" / "taef2_decoder.safetensors"
    save_to = tmp_path / "out" / "p.png"
    proc = subprocess.run(
        [sys.executable, "-c", _DECODE_FAILURE_CHILD, str(converted), str(save_to), on_error],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0, f"child exited {proc.returncode}: {proc.stderr[-2000:]}"
    assert not save_to.parent.exists() or list(save_to.parent.iterdir()) == []
    result: dict[str, object] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def test_a_decode_that_fails_on_evaluation_follows_the_default_policy(tmp_path: Path) -> None:
    """Catches: the decoded frame first evaluated inside `np.array`, where an MLX failure aborts
    the process instead of logging the warning and switching previews off."""
    result = _run_decode_failure(tmp_path, "disable")

    assert result["raised"] is None
    assert result["disabled"] is True
    warnings = result["warnings"]
    assert isinstance(warnings, list)
    assert len(warnings) == 1
    assert warnings[0].startswith("live preview failed at step 0:")


def test_a_decode_that_fails_on_evaluation_raises_under_the_raise_policy(tmp_path: Path) -> None:
    """Catches: the decoded frame first evaluated inside `np.array`, where an MLX failure aborts
    the process instead of reaching the caller as a RuntimeError."""
    result = _run_decode_failure(tmp_path, "raise")

    assert isinstance(result["raised"], str)
    assert result["disabled"] is False
    assert result["warnings"] == []


def _record_evals(monkeypatch: pytest.MonkeyPatch, watched: list[object]) -> list[object]:
    """Wrap `mx.eval` (the same object the integration module calls) to record which of the
    `watched` step arrays it forces; every call still goes to the real `mx.eval`."""
    real_eval = mx.eval
    evaluated: list[object] = []

    def _eval(*arrays: object) -> None:
        evaluated.extend(a for a in arrays if any(a is step for step in watched))
        real_eval(*arrays)

    monkeypatch.setattr(mx, "eval", _eval)
    return evaluated


@pytest.mark.parametrize("on_error", ["disable", "raise"])
def test_a_failing_step_propagates_unchanged_and_leaves_previews_on(
    offline_taef2: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    on_error: str,
) -> None:
    """Catches: the step graph first forced inside the preview's `try`, so a transformer failure
    is logged as "live preview failed", previews switch off, and the step error is swallowed.

    The step latent is a real graph that fails in the real `mx.eval`; nothing is stubbed. If
    the step eval were dropped, the decoded frame's own eval would raise before NumPy reads it.
    """
    import logging

    with pytest.raises(RuntimeError) as direct:
        mx.eval(_failing_graph((1, 1, 128)))
    cb = LivePreviewCallback(
        variant="taef2",
        every=1,
        save_to=tmp_path / "p.png",
        latent_height=1,
        latent_width=1,
        on_error=on_error,  # type: ignore[arg-type]
    )
    step = _failing_graph((1, 1, 128))
    entered: list[int] = []
    real_emit = cb._emit_preview

    def _spy_emit(idx: int, latents: mx.array, config: object) -> None:
        entered.append(idx)
        real_emit(idx, latents, config)

    monkeypatch.setattr(cb, "_emit_preview", _spy_emit)

    with (
        caplog.at_level(logging.WARNING, logger="mlx_taef"),
        pytest.raises(RuntimeError) as raised,
    ):
        cb.call_in_loop(0, 0, "", step, None, None)

    assert str(raised.value) == str(direct.value)
    assert cb._disabled is False
    assert entered == []
    assert not (tmp_path / "p.png").exists()
    assert not any("live preview failed" in message for message in caplog.messages)


def test_only_steps_that_emit_a_preview_force_the_step_graph(
    offline_taef2: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: the eval placed before the `every` early return, which forces the graph on
    every step (an extra sync per skipped step), or not placed at all."""
    cb = LivePreviewCallback(
        variant="taef2", every=2, save_to=tmp_path / "p.png", latent_height=1, latent_width=1
    )
    steps = [mx.full((1, 1, 128), float(i)) for i in range(3)]
    evaluated = _record_evals(monkeypatch, list(steps))

    for step in steps:
        cb.call_in_loop(0, 0, "", step, None, None)

    assert [id(a) for a in evaluated] == [id(steps[0]), id(steps[2])]


def test_the_prediction_is_the_graph_forced_when_it_is_the_preview_source(
    offline_taef2: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: the eval forcing `latents` while the preview decodes `denoised`, which leaves a
    failure in the prediction's graph inside the preview's error handling."""
    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)
    evaluated = _record_evals(monkeypatch, [latents, denoised])

    cb.call_in_loop(0, 0, "p", latents, _FakeConfig(64, 64), None, denoised=denoised)

    assert [id(a) for a in evaluated] == [id(denoised)]
    assert cb.last_preview_source == "prediction"


def test_before_loop_resets_disabled_state(offline_taef2: object) -> None:
    cb = LivePreviewCallback(variant="taef2")
    cb._disabled = True

    cb.call_before_loop(0, "", mx.zeros((1, 1, 128)), None)

    assert cb._disabled is False


def test_try_extract_bn_failure_shapes_return_none() -> None:
    from mlx_taef.integrations.mflux import _try_extract_bn

    class _Raises:
        @property
        def vae(self) -> object:
            raise RuntimeError("unexpected mflux shape")

    assert _try_extract_bn(object()) == (None, None, None)
    assert _try_extract_bn(type("Flux", (), {"vae": object()})()) == (None, None, None)
    assert _try_extract_bn(type("Flux", (), {"vae": type("VAE", (), {"bn": None})()})()) == (
        None,
        None,
        None,
    )
    assert _try_extract_bn(type("Flux", (), {"vae": type("VAE", (), {"bn": object()})()})()) == (
        None,
        None,
        None,
    )
    assert _try_extract_bn(_Raises()) == (None, None, None)


def test_bn_eps_must_be_positive_before_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx_taef import TAEF2

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("model load reached before bn_eps validation")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    with pytest.raises(ValueError, match="bn_eps"):
        LivePreviewCallback(variant="taef2", bn_eps=0)


def test_numbered_frames_write_distinct_paths(offline_taef2: object, tmp_path: Path) -> None:
    cb = LivePreviewCallback(
        variant="taef2",
        numbered_frames=True,
        save_to=tmp_path / "preview.webp",
        latent_height=1,
        latent_width=1,
    )
    packed = mx.zeros((1, 1, 128))
    cb.call_in_loop(0, 0, "", packed, None, None)
    cb.call_in_loop(0, 0, "", packed, None, None)

    assert [path.name for path in cb.saved_paths] == ["preview_step00.webp", "preview_step01.webp"]
    assert all(path.exists() for path in cb.saved_paths)


def _callback_with_str_save_to(
    given: str, target: Path, *, numbered_frames: bool
) -> LivePreviewCallback:
    """A taef2 callback whose `save_to` is the str form of `target`, passed the way `given` names:
    to the constructor, or assigned after construction over a different first path."""
    if given == "constructor":
        return LivePreviewCallback(
            variant="taef2",
            every=1,
            numbered_frames=numbered_frames,
            save_to=str(target),
            latent_height=1,
            latent_width=1,
            on_error="raise",
        )
    cb = LivePreviewCallback(
        variant="taef2",
        every=1,
        numbered_frames=numbered_frames,
        save_to=target.parent.parent / "first.png",
        latent_height=1,
        latent_width=1,
        on_error="raise",
    )
    cb.save_to = str(target)
    return cb


_STR_SAVE_TO_GIVEN = pytest.mark.parametrize(
    "given", ["constructor", "assigned"], ids=["str-to-constructor", "str-assigned-after"]
)


@_STR_SAVE_TO_GIVEN
def test_save_to_given_as_str_names_numbered_frames_next_to_it(
    offline_taef2: object, tmp_path: Path, given: str
) -> None:
    """A str `save_to`, given to the constructor or assigned after construction, is stored as a
    Path and used as the numbered-frame template. Catches: the str stored as is (no Path)."""
    cb = _callback_with_str_save_to(
        given, tmp_path / "gallery" / "seed7.webp", numbered_frames=True
    )

    assert isinstance(cb.save_to, Path)
    assert cb.save_to == tmp_path / "gallery" / "seed7.webp"
    packed = mx.zeros((1, 1, 128))
    cb.call_in_loop(0, 0, "", packed, None, None)
    cb.call_in_loop(0, 0, "", packed, None, None)
    assert cb.saved_paths == [
        tmp_path / "gallery" / "seed7_step00.webp",
        tmp_path / "gallery" / "seed7_step01.webp",
    ]
    assert all(path.is_file() for path in cb.saved_paths)


@_STR_SAVE_TO_GIVEN
def test_save_to_given_as_str_receives_the_single_frame_preview(
    offline_taef2: object, tmp_path: Path, given: str
) -> None:
    """In single-frame mode a str `save_to`, given to the constructor or assigned after
    construction, is stored as a Path and is the file written."""
    out = tmp_path / "out"
    out.mkdir()
    cb = _callback_with_str_save_to(given, out / "seed7.png", numbered_frames=False)

    assert isinstance(cb.save_to, Path)
    cb.call_in_loop(0, 0, "", mx.zeros((1, 1, 128)), None, None)
    assert cb.saved_paths == [out / "seed7.png"]
    assert sorted(p.name for p in out.iterdir()) == ["seed7.png"]


@pytest.mark.parametrize("bad", [None, 7], ids=["None", "int"])
def test_save_to_assigned_a_non_path_raises_type_error_and_keeps_the_old_path(
    offline_taef2: object, tmp_path: Path, bad: object
) -> None:
    """Assigning something that is neither a str nor a path raises TypeError at assignment,
    not at the first preview write, and the previous `save_to` stays in place.
    Catches: the value stored without converting it to a Path."""
    cb = LivePreviewCallback(variant="taef2", save_to=tmp_path / "first.png")

    with pytest.raises(TypeError):
        cb.save_to = bad  # type: ignore[assignment]
    assert cb.save_to == tmp_path / "first.png"


def test_missing_binding_raises_under_strict_policy(offline_taef2: object) -> None:
    cb = LivePreviewCallback(variant="taef2", on_error="raise")

    class _NoBindingKernel:
        name = "broken"
        integration = None

    class _NoBindingModel:
        _kernel = _NoBindingKernel()

    cb.model = _NoBindingModel()  # type: ignore[assignment]

    with pytest.raises(ValueError, match="no mflux binding"):
        cb.call_in_loop(0, 0, "", mx.zeros((1, 1, 128)), None, None)


def test_call_before_loop_resets_iter_and_saved_paths(
    offline_taef2: object, tmp_path: Path
) -> None:
    """A callback reused across generations resets its step counter + gallery via
    call_before_loop (mflux dispatches it before each denoise loop). Without the reset the
    `every` cadence and numbered-frame indices continue from the prior generation."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(
        variant="taef2", every=1, save_to=tmp_path / "p.png", latent_height=4, latent_width=4
    )
    packed = mx.zeros((1, 4 * 4, 128))
    cb.call_in_loop(t=0, seed=0, prompt="", latents=packed, config=None, time_steps=None)
    cb.call_in_loop(t=0, seed=0, prompt="", latents=packed, config=None, time_steps=None)
    assert cb._iter == 2
    assert len(cb.saved_paths) == 2

    cb.call_before_loop(seed=0, prompt="", latents=packed, config=None)
    assert cb._iter == 0
    assert cb.saved_paths == []


def test_callback_registers_as_before_loop_subscriber(offline_taef2: object) -> None:
    """mflux only dispatches call_before_loop to subscribers it files under before_loop;
    prove LivePreviewCallback lands there so the per-generation reset actually fires."""
    from mflux.callbacks.callback_registry import CallbackRegistry

    from mlx_taef.integrations.mflux import LivePreviewCallback

    reg = CallbackRegistry()
    cb = LivePreviewCallback(variant="taef2", save_to="/tmp/p.png")
    reg.register(cb)
    assert cb in reg.before_loop_callbacks()
    assert cb in reg.in_loop_callbacks()


def test_strict_error_policy_emits_preview_on_success(
    offline_taef2: object, tmp_path: Path
) -> None:
    """on_error="raise" with a healthy save emits exactly one preview per step —
    a dropped early-return would double-emit through the fallthrough handler."""
    cb = LivePreviewCallback(
        variant="taef2",
        save_to=tmp_path / "p.png",
        latent_height=1,
        latent_width=1,
        on_error="raise",
    )

    cb.call_in_loop(0, 0, "", mx.zeros((1, 1, 128)), None, None)

    assert len(cb.saved_paths) == 1
    assert cb.saved_paths[0].exists()


# ---------------------------------------------------------------------------
# Variant inference from the mflux model
# ---------------------------------------------------------------------------


@dataclass
class _FakeModelConfig:
    model_name: str
    aliases: list[str]
    base_model: str | None = None


@dataclass
class _FakeFluxWithConfig:
    """An mflux model as the callback sees it: the `model_config` attribute every mflux
    initializer sets (`model.model_config = model_config`), and nothing else."""

    model_config: _FakeModelConfig


@pytest.fixture
def offline_zimage(monkeypatch: pytest.MonkeyPatch) -> object:
    """Z-Image reuses the TAEF1 weights, so the committed taef1 decoder keeps it offline."""
    from mlx_taef import ZImage

    converted = Path(__file__).parent / "converted" / "taef1_decoder.safetensors"
    real = ZImage.from_pretrained_local(converted)
    monkeypatch.setattr(ZImage, "from_pretrained", classmethod(lambda cls, **kw: real))
    return real


def test_callback_infers_the_variant_from_the_mflux_model(offline_zimage: object) -> None:
    """Catches: `LivePreviewCallback(flux=model)` still landing on taef2 for a Z-Image model,
    which fails with a wrong-channel error at the first preview step."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _FakeFluxWithConfig(
        _FakeModelConfig("Tongyi-MAI/Z-Image-Turbo", ["z-image-turbo", "zimage-turbo"])
    )
    callback = LivePreviewCallback(flux=flux)

    assert callback.variant == "zimage"
    assert callback.model is offline_zimage


def test_explicit_variant_wins_over_the_model_config(offline_taef2: object) -> None:
    """Catches: inference overriding a deliberate `variant=` (a user previewing a Z-Image
    fine-tune through taef2 on purpose, or working around a wrong registry entry)."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _FakeFluxWithConfig(_FakeModelConfig("Tongyi-MAI/Z-Image-Turbo", ["z-image-turbo"]))
    callback = LivePreviewCallback(flux=flux, variant="taef2")

    assert callback.variant == "taef2"
    assert callback.model is offline_taef2


def test_no_flux_and_no_variant_keeps_the_taef2_default(offline_taef2: object) -> None:
    """Catches: the pure-decoder construction `LivePreviewCallback()` (no mflux model in hand)
    starting to raise; it must keep the documented taef2 default."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    callback = LivePreviewCallback()

    assert callback.variant == "taef2"


def test_unknown_mflux_model_raises_before_any_weights_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches: an unsupported model (Lens, FIBO, a new family) falling back to taef2 and
    failing later, instead of a construction-time error that names the model and the fix."""
    from mlx_taef import TAEF2
    from mlx_taef.errors import UnsupportedMfluxModelError
    from mlx_taef.integrations.mflux import LivePreviewCallback

    def _boom(cls: object, **kw: object) -> object:
        raise AssertionError("from_pretrained reached: inference must fail before loading")

    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(_boom))
    flux = _FakeFluxWithConfig(_FakeModelConfig("Comfy-Org/Lens", ["lens-turbo", "lens"]))

    with pytest.raises(UnsupportedMfluxModelError) as excinfo:
        LivePreviewCallback(flux=flux)
    assert "Comfy-Org/Lens" in str(excinfo.value)
    assert "variant=" in str(excinfo.value)


def test_flux_without_a_model_config_is_rejected_with_the_fix_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches: an object that is not an mflux model (or a fork without `model_config`) being
    read as "no model" and silently defaulting to taef2."""
    from mlx_taef import TAEF2
    from mlx_taef.errors import UnsupportedMfluxModelError
    from mlx_taef.integrations.mflux import LivePreviewCallback

    monkeypatch.setattr(
        TAEF2, "from_pretrained", classmethod(lambda cls, **kw: pytest.fail("loaded weights"))
    )

    with pytest.raises(UnsupportedMfluxModelError, match="model_config"):
        LivePreviewCallback(flux=object())


def test_inferred_variant_survives_the_real_mflux_model_config(offline_taef2: object) -> None:
    """Catches: drift between the resolver and the real mflux ModelConfig object the callback
    receives (attribute renamed, aliases moved), which no fake can detect."""
    mflux_config = pytest.importorskip("mflux.models.common.config.model_config")
    from mlx_taef.integrations.mflux import LivePreviewCallback

    flux = _FakeFluxWithConfig(mflux_config.ModelConfig.flux2_klein_base_4b())  # type: ignore[arg-type]
    callback = LivePreviewCallback(flux=flux)

    assert callback.variant == "taef2"


# ---------------------------------------------------------------------------
# FLUX 3 Image Klein through the TAEF2 binding
# ---------------------------------------------------------------------------


@dataclass
class _FakeFlux3Model:
    """An mflux FLUX 3 Image Klein model as the callback sees it: the real `ModelConfig` the
    mflux initializer sets, and (for the batch-norm opt-in) a `vae.bn` like `Flux2VAE.bn`.
    Nothing here builds or loads an mflux model."""

    model_config: object
    vae: _FakeVAE | None = None


@pytest.mark.parametrize("factory", ["flux3_image_klein", "flux3_image_klein_base"])
def test_a_flux_3_image_klein_model_gets_the_taef2_preview(
    offline_taef2: object, factory: str
) -> None:
    """`LivePreviewCallback(flux=model)` with the real mflux 0.24 `ModelConfig` of both FLUX 3
    Image Klein models. Catches: the taef2 binding not claiming FLUX 3, so the callback raises
    `UnsupportedMfluxModelError` at construction instead of previewing."""
    from mflux.models.common.config.model_config import ModelConfig

    from mlx_taef.integrations.mflux import LivePreviewCallback

    callback = LivePreviewCallback(flux=_FakeFlux3Model(getattr(ModelConfig, factory)()))

    assert callback.variant == "taef2"
    assert callback.model is offline_taef2


def _flux3_preview_through_real_dispatcher(
    cb: LivePreviewCallback, model_config: object, height: int, width: int
) -> mx.array:
    """Run one step through mflux's real `GenerationContext.in_loop` with the in-loop latent
    mflux's own `Flux3LatentCreator.create_noise` builds (flux3_latent_creator.py:21-26:
    `(1, (H//16)*(W//16), 128)` float32), as `flux3_klein_core.py:115` calls the hook. Returns
    the latent handed over."""
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.callbacks.generation_context import GenerationContext
    from mflux.models.common.config.config import Config
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    registry = CallbackRegistry()
    registry.register(cb)
    cfg = Config(model_config=model_config, height=height, width=width)  # type: ignore[arg-type]
    ctx = GenerationContext(registry, 7, "p", cfg)
    latents = Flux3LatentCreator.create_noise(7, height, width)
    assert latents.shape == (1, (height // 16) * (width // 16), 128)
    ctx.before_loop(latents)
    ctx.in_loop(0, latents)
    return latents


def _decode_mflux_flux3_unpack(cb: LivePreviewCallback, nchw_32: mx.array) -> np.ndarray:
    """Decode an mflux-unpacked `(1, 32, 2h, 2w)` latent with the callback's own TAEF2."""
    return np.array(cb.model.decode_image(mx.transpose(nchw_32, (0, 2, 3, 1)))[0])


def test_a_flux_3_step_through_the_real_dispatcher_writes_a_full_size_taef2_preview(
    offline_taef2: object, tmp_path: Path
) -> None:
    """A 48x80 FLUX 3 Image Klein step: the callback is built from the real FLUX 3 config, the
    dims come from mflux's pixel Config at fire time (48//16 x 80//16 = 3x5 tokens), the unpack
    gives a 6x10 32-channel latent and TAEF2 upsamples 8x to 48x80 pixels. The pixels equal
    TAEF2 on mflux's own FLUX 3 unpack (`Flux3LatentCreator.unpack_latents`,
    flux3_latent_creator.py:42-50, then `Flux2VAE._unpatchify_latents`, vae.py:81-87).
    Catches: FLUX 3 refused at construction, a wrong token-grid divisor or an h/w swap (wrong
    image size on this non-square grid), or an unpack that scrambles channels (wrong pixels)."""
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    height, width = 48, 80
    model_config = ModelConfig.flux3_image_klein()
    cb = LivePreviewCallback(
        flux=_FakeFlux3Model(model_config), every=1, save_to=tmp_path / "p.png", on_error="raise"
    )
    latents = _flux3_preview_through_real_dispatcher(cb, model_config, height, width)

    assert cb.last_preview_source == "latents"
    written = Image.open(tmp_path / "p.png")
    assert written.size == (width, height)
    mflux_unpacked = Flux2VAE._unpatchify_latents(
        Flux3LatentCreator.unpack_latents(latents, height, width)
    )
    assert np.array_equal(np.array(written), _decode_mflux_flux3_unpack(cb, mflux_unpacked))


def test_a_flux_3_preview_with_auto_bn_applies_the_vae_batch_norm_inverse(
    offline_taef2: object, tmp_path: Path
) -> None:
    """`auto_bn=True` on a FLUX 3 model whose `vae.bn` carries per-channel statistics: the
    preview is TAEF2 on mflux's own `Flux2VAE.unpack_packed_latents` (vae.py:60-68: BN inverse
    in the 128-channel patchified space, then unpatchify), which FLUX 3 decode uses
    (flux3_latent_creator.py:61-66). Catches: the opt-in ignored for an inferred FLUX 3 variant
    (pixels equal the no-BN decode), or the inverse moved after the unpatchify, where the 128
    statistics meet 32 channels and the step raises a broadcast error (`on_error="raise"`)
    before any preview is written."""
    from types import SimpleNamespace

    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    height, width = 48, 80
    bn = _FakeBN(
        running_mean=mx.arange(128).astype(mx.float32) / 64.0 - 1.0,
        running_var=mx.arange(128).astype(mx.float32) / 32.0 + 0.5,
        eps=1e-4,
    )
    model_config = ModelConfig.flux3_image_klein_base()
    cb = LivePreviewCallback(
        flux=_FakeFlux3Model(model_config, vae=_FakeVAE(bn=bn)),
        auto_bn=True,
        every=1,
        save_to=tmp_path / "p.png",
        on_error="raise",
    )
    assert cb.variant == "taef2"
    assert cb.resolved_bn == "auto"
    latents = _flux3_preview_through_real_dispatcher(cb, model_config, height, width)

    nchw_128 = Flux3LatentCreator.unpack_latents(latents, height, width)
    vae_like = SimpleNamespace(bn=bn, _unpatchify_latents=Flux2VAE._unpatchify_latents)
    with_inverse = Flux2VAE.unpack_packed_latents(vae_like, nchw_128)  # type: ignore[arg-type]
    without_inverse = Flux2VAE._unpatchify_latents(nchw_128)
    written = np.array(Image.open(tmp_path / "p.png"))
    assert np.array_equal(written, _decode_mflux_flux3_unpack(cb, with_inverse))
    assert not np.array_equal(written, _decode_mflux_flux3_unpack(cb, without_inverse))


def test_bad_variant_message_names_the_resolved_value_not_the_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches: a kernel that ships an mflux binding without a `_VARIANT_CLASSES` entry making
    the callback report "got None" (the argument the user never passed) instead of the
    inferred name that has no class."""
    import mlx_taef.integrations.mflux as m

    monkeypatch.setattr(m, "_infer_variant", lambda flux: "some-new-kernel")
    with pytest.raises(ValueError, match="some-new-kernel"):
        m.LivePreviewCallback(flux=object())


# ---------------------------------------------------------------------------
# Per-step predicted image (mflux `denoised`)
# ---------------------------------------------------------------------------


def _packed_klein_latent(seed: int) -> mx.array:
    """A packed FLUX.2 Klein in-loop latent for a 64x64 image: (1, 16, 128)."""
    return mx.random.normal((1, 16, 128), key=mx.random.key(seed))


def _decode_as_callback_would(cb: object, latent: mx.array) -> np.ndarray:
    from mlx_taef.kernels import UnpackContext

    binding = cb.model._kernel.integration  # type: ignore[attr-defined]
    ctx = UnpackContext(latent_height=4, latent_width=4)
    return np.array(cb.model.decode_image(binding.unpack(latent, ctx))[0])  # type: ignore[attr-defined]


def test_preview_decodes_the_predicted_image_when_mflux_offers_it(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: `denoised` accepted but ignored, so previews keep showing the noisy latent that
    is unrecognisable for most of the run."""
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=latents,
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=denoised,
    )

    saved = np.array(Image.open(tmp_path / "p.png"))
    assert np.array_equal(saved, _decode_as_callback_would(cb, denoised))
    assert not np.array_equal(saved, _decode_as_callback_would(cb, latents))
    assert cb.last_preview_source == "prediction"


def test_preview_falls_back_to_the_latents_when_no_prediction_is_offered(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: the prediction path breaking the latent preview; mflux passes `denoised` as None
    for every model that does not compute a prediction."""
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    latents = _packed_klein_latent(0)
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=latents,
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=None,
    )

    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, latents)
    )
    assert cb.last_preview_source == "latents"


def test_source_latents_keeps_decoding_the_noisy_latent(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: `preview_source="latents"` (for someone debugging a sampler) being overridden
    by the prediction."""
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(
        variant="taef2", every=1, save_to=tmp_path / "p.png", preview_source="latents"
    )
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=latents,
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=denoised,
    )

    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, latents)
    )
    assert cb.last_preview_source == "latents"


def test_unknown_preview_source_is_rejected_before_weights_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches: a typo such as `preview_source="predicted"` silently behaving like "auto"."""
    from mlx_taef import TAEF2
    from mlx_taef.integrations.mflux import LivePreviewCallback

    monkeypatch.setattr(
        TAEF2, "from_pretrained", classmethod(lambda cls, **kw: pytest.fail("loaded weights"))
    )
    with pytest.raises(ValueError, match="preview_source"):
        LivePreviewCallback(variant="taef2", preview_source="predicted")  # type: ignore[arg-type]


def test_real_mflux_in_loop_dispatch_hands_over_the_prediction(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: the opt-in not firing against the REAL dispatcher (mflux passes `denoised` only
    to a `call_in_loop` that declares a keyword-capable parameter named exactly `denoised`), and
    any in-loop keyword this mflux passes that the callback does not accept."""
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.callbacks.generation_context import GenerationContext
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    registry = CallbackRegistry()
    registry.register(cb)
    cfg = Config(model_config=ModelConfig.flux2_klein_base_4b(), height=64, width=64)
    ctx = GenerationContext(registry, 42, "p", cfg)
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)

    ctx.in_loop(0, latents)
    assert cb.last_preview_source == "latents"

    ctx.in_loop(1, latents, denoised=denoised)
    assert cb.last_preview_source == "prediction"
    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, denoised)
    )


def test_live_preview_survives_a_future_in_loop_keyword_through_the_real_dispatcher(
    offline_taef2: object, tmp_path: Path
) -> None:
    """A later mflux may pass the in-loop hook one more keyword to every subscriber, the way
    0.19 did to the before-loop hook; that TypeError would escape `on_error` and end the user's
    generation. The installed GenerationContext.in_loop runs for real: the subscriber it sees is
    the callback's bound `call_in_loop` with one extra keyword pre-applied (a partial), so the
    dispatcher's own opt-in check reads the callback's signature through it. Catches: no `**`
    catch-all on `call_in_loop` (the call raises TypeError, and the partial's signature
    cannot even be read, so the prediction is lost), or the catch-all replacing the
    named `denoised` parameter (the opt-in check stops seeing it, the prediction never comes)."""
    import functools
    import types

    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.callbacks.generation_context import GenerationContext
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    future = functools.partial(cb.call_in_loop, some_future_step_output=object())
    registry = CallbackRegistry()
    registry.register(types.SimpleNamespace(call_in_loop=future))
    cfg = Config(model_config=ModelConfig.flux2_klein_base_4b(), height=64, width=64)
    ctx = GenerationContext(registry, 42, "p", cfg)
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)

    ctx.in_loop(0, latents)
    assert cb.last_preview_source == "latents"

    ctx.in_loop(1, latents, denoised=denoised)
    assert cb.last_preview_source == "prediction"
    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, denoised)
    )


def _load_live_preview_example() -> object:
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "examples" / "mflux_live_preview.py"
    spec = importlib.util.spec_from_file_location("_example_live_preview", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_example_subclass_keeps_the_prediction_opt_in() -> None:
    """Catches: `examples/mflux_live_preview.py` overriding `call_in_loop` without a `denoised`
    parameter. mflux decides whether to pass the prediction from the subclass's own signature,
    so the example would silently switch prediction previews off for anyone who copies it."""
    import inspect

    module = _load_live_preview_example()
    params = inspect.signature(module._TimedPreviewCallback.call_in_loop).parameters  # type: ignore[attr-defined]
    assert "denoised" in params
    assert params["denoised"].kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def test_shipped_example_subclass_forwards_the_prediction_to_the_preview(
    offline_taef2: object, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches: the example keeping `denoised` in its signature but not passing it on to
    `super().call_in_loop`, so its preview still shows the noisy latent."""
    from PIL import Image

    module = _load_live_preview_example()
    cb = module._TimedPreviewCallback(  # type: ignore[attr-defined]
        variant="taef2", every=1, save_to=tmp_path / "p.png"
    )
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)
    cb.call_in_loop(0, 0, "p", latents, _FakeConfig(64, 64), None, denoised=denoised)

    assert cb.last_preview_source == "prediction"
    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, denoised)
    )
    assert "TAEF2 decode + save" in capsys.readouterr().out


def test_shipped_example_subclass_survives_a_future_in_loop_keyword_through_the_real_dispatcher(
    offline_taef2: object, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches: `examples/mflux_live_preview.py` overriding `call_in_loop` without a `**`
    catch-all (anyone who copies it crashes with TypeError when a later mflux passes one more
    in-loop keyword), or the catch-all costing the prediction opt-in (`denoised` no longer seen
    by the dispatcher or not passed on). Forwarding the extra keywords themselves is not
    observable while the parent ignores them. Same real-dispatcher setup as the base-class
    test above."""
    import functools
    import types

    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.callbacks.generation_context import GenerationContext
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig
    from PIL import Image

    module = _load_live_preview_example()
    cb = module._TimedPreviewCallback(  # type: ignore[attr-defined]
        variant="taef2", every=1, save_to=tmp_path / "p.png"
    )
    future = functools.partial(cb.call_in_loop, some_future_step_output=object())
    registry = CallbackRegistry()
    registry.register(types.SimpleNamespace(call_in_loop=future))
    cfg = Config(model_config=ModelConfig.flux2_klein_base_4b(), height=64, width=64)
    ctx = GenerationContext(registry, 42, "p", cfg)
    latents, denoised = _packed_klein_latent(0), _packed_klein_latent(1)

    ctx.in_loop(0, latents)
    assert cb.last_preview_source == "latents"
    assert "TAEF2 decode + save" in capsys.readouterr().out

    ctx.in_loop(1, latents, denoised=denoised)
    assert cb.last_preview_source == "prediction"
    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, denoised)
    )


def test_last_preview_source_reports_only_a_preview_that_was_written(
    offline_taef2: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: `last_preview_source` stamped before the write, so after a failed emission it
    names a source whose preview never reached disk (the file still holds the earlier one)."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=_packed_klein_latent(0),
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=None,
    )
    assert cb.last_preview_source == "latents"

    def _fail_save(image: mx.array, target: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cb, "_save_image", _fail_save)
    cb.call_in_loop(
        t=1,
        seed=0,
        prompt="p",
        latents=_packed_klein_latent(0),
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=_packed_klein_latent(1),
    )

    assert cb._disabled is True
    assert cb.last_preview_source == "latents"


def test_last_preview_source_resets_at_each_generation(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: a callback reused across generations reporting the previous run's source
    before the new run has written anything."""
    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=_packed_klein_latent(0),
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=_packed_klein_latent(1),
    )
    assert cb.last_preview_source == "prediction"

    cb.call_before_loop(
        seed=0, prompt="p", latents=_packed_klein_latent(0), config=_FakeConfig(64, 64)
    )

    assert cb.last_preview_source is None


def test_a_prediction_in_another_layout_falls_back_to_the_latents(
    offline_taef2: object, tmp_path: Path
) -> None:
    """Catches: a future mflux model passing its prediction in a different layout from the
    in-loop latent; decoding it would raise and switch previews off for the whole generation,
    while the latent is still decodable."""
    from PIL import Image

    from mlx_taef.integrations.mflux import LivePreviewCallback

    cb = LivePreviewCallback(variant="taef2", every=1, save_to=tmp_path / "p.png")
    latents = _packed_klein_latent(0)
    cb.call_in_loop(
        t=0,
        seed=0,
        prompt="p",
        latents=latents,
        config=_FakeConfig(64, 64),
        time_steps=None,
        denoised=mx.zeros((1, 32, 8, 8)),
    )

    assert cb._disabled is False
    assert cb.last_preview_source == "latents"
    assert np.array_equal(
        np.array(Image.open(tmp_path / "p.png")), _decode_as_callback_would(cb, latents)
    )


def test_krea2_prediction_is_decoded_through_the_krea2_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches: the prediction path working only for the packed FLUX.2 layout the other tests
    use. Krea 2 is the one family mflux hands a prediction to, and its latent is a 4-D NCHW
    (1, 16, h, w) tensor that the `krea2` unpack transposes."""
    from PIL import Image

    from mlx_taef import Krea2
    from mlx_taef.integrations.mflux import LivePreviewCallback

    converted = Path(__file__).parent / "converted" / "qwen-image_decoder.safetensors"
    real = Krea2.from_pretrained_local(converted)
    monkeypatch.setattr(Krea2, "from_pretrained", classmethod(lambda cls, **kw: real))

    cb = LivePreviewCallback(variant="krea2", every=1, save_to=tmp_path / "k.png")
    latents = mx.random.normal((1, 16, 8, 8), key=mx.random.key(0))
    denoised = mx.random.normal((1, 16, 8, 8), key=mx.random.key(1))
    cb.call_in_loop(0, 0, "p", latents, _FakeConfig(64, 64), None, denoised=denoised)

    binding = cb.model._kernel.integration
    assert binding is not None
    ctx = __import__("mlx_taef.kernels", fromlist=["UnpackContext"]).UnpackContext(
        latent_height=0, latent_width=0
    )
    expected = np.array(cb.model.decode_image(binding.unpack(denoised, ctx))[0])
    assert cb.last_preview_source == "prediction"
    assert np.array_equal(np.array(Image.open(tmp_path / "k.png")), expected)
