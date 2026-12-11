from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_taef.kernels import UnpackContext, get_kernel
from mlx_taef.kernels.flux import unpack_flux1_latent, unpack_flux2_latent


def test_unpack_flux1_rejects_non_64_channels():
    with pytest.raises(ValueError, match="64-channel"):
        unpack_flux1_latent(mx.zeros((1, 16, 16)), UnpackContext(latent_height=4, latent_width=4))


def test_flux_unpacks_reject_sequence_length_mismatch() -> None:
    ctx = UnpackContext(latent_height=2, latent_width=3)
    with pytest.raises(ValueError, match=r"expected 6.*got 5"):
        unpack_flux1_latent(mx.zeros((1, 5, 64)), ctx)
    with pytest.raises(ValueError, match=r"expected 6.*got 5"):
        unpack_flux2_latent(mx.zeros((1, 5, 128)), ctx)


def test_unpack_flux1_matches_mflux_unpack_latents_oracle():
    pytest.importorskip("mflux")
    from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator

    lh = lw = 2
    packed = mx.arange(lh * lw * 64).reshape(1, lh * lw, 64).astype(mx.float32)
    oracle_nchw = FluxLatentCreator.unpack_latents(packed, height=lh * 16, width=lw * 16)
    expected = np.array(mx.transpose(oracle_nchw, (0, 2, 3, 1)))  # NHWC
    out = np.array(unpack_flux1_latent(packed, UnpackContext(latent_height=lh, latent_width=lw)))
    assert out.shape == (1, lh * 2, lw * 2, 16)
    assert np.array_equal(out, expected)


def test_unpack_flux2_matches_mflux_composed_unpack_oracle():
    """FLUX.2's inverse lives upstream as two statics; composed they are the packed-sequence oracle.

    Catches: any wrong axis order in the 128 -> 32 channel unpatchify (swapped patch axes, channel
    vs patch interleave) or an lh/lw swap in the sequence reshape. `arange` makes every permutation
    an exact mismatch; the non-square grid makes an h/w swap a shape or value mismatch.
    """
    pytest.importorskip("mflux")
    from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    lh, lw = 2, 3
    packed = mx.arange(lh * lw * 128).reshape(1, lh * lw, 128).astype(mx.float32)
    nchw_128 = Flux2LatentCreator.unpack_latents(packed, lh * 16, lw * 16)  # (1, 128, lh, lw)
    oracle_nchw = Flux2VAE._unpatchify_latents(nchw_128)  # (1, 32, lh*2, lw*2)
    expected = np.array(mx.transpose(oracle_nchw, (0, 2, 3, 1)))  # NHWC
    out = np.array(unpack_flux2_latent(packed, UnpackContext(latent_height=lh, latent_width=lw)))
    assert out.shape == (1, lh * 2, lw * 2, 32)
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(("lh", "lw"), [(2, 3), (3, 2)])
def test_unpack_flux2_inverts_mflux_flux3_patchify_and_pack(batch: int, lh: int, lw: int) -> None:
    """FLUX 3 Image Klein previews through the FLUX.2 unpack; this pins that against mflux
    0.24.0's own FLUX 3 statics, the path `Flux3LatentCreator.encode_tokens` takes
    (flux3_latent_creator.py:53-59):

    - `Flux2LatentCreator.patchify_latents` (flux2_latent_creator.py:7-17): (B, 32, 2h, 2w) ->
      (B, 128, h, w), channel index `c*4 + dy*2 + dx`;
    - `Flux3LatentCreator.pack_latents` (flux3_latent_creator.py:37-39, which is
      `Flux2LatentCreator.pack_latents`, flux2_latent_creator.py:19-22): -> (B, h*w, 128);
    - back again with `Flux3LatentCreator.unpack_latents(latents, H, W)` on pixel H, W
      (flux3_latent_creator.py:41-50) then `Flux2VAE._unpatchify_latents` (vae.py:81-87).

    `arange` over the whole tensor (both batch items distinct) makes any permutation an exact
    mismatch. Catches: an lh/lw swap in the sequence reshape (the transposed grid cases), a wrong
    axis order in the 128 -> 32 unpatchify (dy/dx swapped, channel vs patch interleave), or a
    batch item read from the other's tokens.
    """
    pytest.importorskip("mflux")
    from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    original = mx.arange(batch * 32 * 2 * lh * 2 * lw).reshape(batch, 32, 2 * lh, 2 * lw)
    original = original.astype(mx.float32)
    packed = Flux3LatentCreator.pack_latents(Flux2LatentCreator.patchify_latents(original))
    assert packed.shape == (batch, lh * lw, 128)

    out = np.array(unpack_flux2_latent(packed, UnpackContext(latent_height=lh, latent_width=lw)))

    assert out.shape == (batch, 2 * lh, 2 * lw, 32)
    assert np.array_equal(out, np.array(mx.transpose(original, (0, 2, 3, 1))))
    mflux_unpacked = Flux2VAE._unpatchify_latents(
        Flux3LatentCreator.unpack_latents(packed, lh * 16, lw * 16)
    )
    assert np.array_equal(out, np.array(mx.transpose(mflux_unpacked, (0, 2, 3, 1))))


class _StubFlux2VAE:
    """Stands in for mflux's `Flux2VAE` at the two FLUX 3 codec entry points, with no weights.

    `encode` returns a fixed plain latent `(B, 32, 2h, 2w)`; `bn` holds identity statistics
    with `eps=0.0`, so mflux's normalization `(x - 0) / sqrt(1 + 0)` is exact, and a change to
    the normalization inside `encode_tokens` cannot be detected here; and
    `decode_packed_latents` records the `(B, 128, h, w)` tensor mflux hands it, before the
    real VAE would apply its batch-norm inverse and unpatchify."""

    def __init__(self, latent: mx.array | None = None) -> None:
        self._latent = latent
        self.bn = SimpleNamespace(running_mean=mx.zeros(128), running_var=mx.ones(128), eps=0.0)
        self.decoded: list[mx.array] = []

    def encode(self, image: mx.array) -> mx.array:
        assert self._latent is not None
        return self._latent

    def decode_packed_latents(self, packed: mx.array, tiling_config: object = None) -> mx.array:
        self.decoded.append(packed)
        return packed


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(("lh", "lw"), [(2, 3), (3, 2)])
def test_unpack_flux2_matches_what_mflux_flux3_decode_tokens_hands_the_vae(
    batch: int, lh: int, lw: int
) -> None:
    """The expected value comes from mflux 0.24.0's own FLUX 3 decode entry point,
    `Flux3LatentCreator.decode_tokens` (flux3_latent_creator.py:61-66): whatever it hands
    `vae.decode_packed_latents`, unpatchified by `Flux2VAE._unpatchify_latents` (vae.py:81-87),
    is the latent the preview must decode when no batch-norm inverse is applied.

    Catches: an mflux release that reorders or regroups FLUX 3 tokens inside `decode_tokens`
    while `pack_latents` stays FLUX.2's (the hand-composed oracle above stays green), an lh/lw
    swap (the transposed grids), or one batch item read from the other's tokens."""
    pytest.importorskip("mflux")
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    tokens = mx.arange(batch * lh * lw * 128).reshape(batch, lh * lw, 128).astype(mx.float32)
    vae = _StubFlux2VAE()
    Flux3LatentCreator.decode_tokens(vae, tokens, lh, lw)

    (handed_to_vae,) = vae.decoded
    assert handed_to_vae.shape == (batch, 128, lh, lw)
    expected = np.array(mx.transpose(Flux2VAE._unpatchify_latents(handed_to_vae), (0, 2, 3, 1)))
    out = np.array(unpack_flux2_latent(tokens, UnpackContext(latent_height=lh, latent_width=lw)))
    assert out.shape == (batch, 2 * lh, 2 * lw, 32)
    assert np.array_equal(out, expected)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(("lh", "lw"), [(2, 3), (3, 2)])
def test_unpack_flux2_inverts_mflux_flux3_encode_tokens(batch: int, lh: int, lw: int) -> None:
    """mflux 0.24.0's own FLUX 3 encode entry point, `Flux3LatentCreator.encode_tokens`
    (flux3_latent_creator.py:53-59), turns a plain `(B, 32, 2h, 2w)` latent into the
    `(B, h*w, 128)` tokens the denoising loop carries; with identity batch-norm statistics
    our unpack must give that latent back exactly, in NHWC.

    Catches: an mflux release that patchifies or packs FLUX 3 differently inside
    `encode_tokens` (the hand-composed oracle above never calls it), a wrong axis order in
    our 128 -> 32 unpatchify, or an lh/lw swap."""
    pytest.importorskip("mflux")
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    original = mx.arange(batch * 32 * 2 * lh * 2 * lw).reshape(batch, 32, 2 * lh, 2 * lw)
    original = original.astype(mx.float32)
    vae = _StubFlux2VAE(latent=original)
    image = mx.zeros((batch, 3, 16 * lh, 16 * lw))
    tokens = Flux3LatentCreator.encode_tokens(vae, image)

    assert tokens.shape == (batch, lh * lw, 128)
    out = np.array(unpack_flux2_latent(tokens, UnpackContext(latent_height=lh, latent_width=lw)))
    assert np.array_equal(out, np.array(mx.transpose(original, (0, 2, 3, 1))))


def test_binding_dispatch_routes_each_model_to_its_unpack():
    from mlx_taef.kernels.qwen import unpack_qwen_latent
    from mlx_taef.kernels.zimage import unpack_zimage_latent

    assert get_kernel("taef1").integration.unpack is unpack_flux1_latent
    assert get_kernel("taef2").integration.unpack is unpack_flux2_latent
    assert get_kernel("zimage").integration.unpack is unpack_zimage_latent
    assert get_kernel("qwen-image").integration.unpack is unpack_qwen_latent


def test_krea2_kernel_binding_uses_krea2_unpack():
    from mlx_taef.kernels import get_kernel
    from mlx_taef.kernels.krea2 import unpack_krea2_latent

    assert get_kernel("krea2").integration.unpack is unpack_krea2_latent


def test_flux1_callback_end_to_end_writes_preview(monkeypatch, tmp_path):
    pytest.importorskip("mflux")
    from pathlib import Path

    from mlx_taef.api import TAEF1
    from mlx_taef.integrations.mflux import LivePreviewCallback

    converted = Path(__file__).parent / "converted"
    real = TAEF1.from_pretrained_local(converted / "taef1_decoder.safetensors")
    monkeypatch.setattr(TAEF1, "from_pretrained", classmethod(lambda cls, **kw: real))

    lh = lw = 8
    cb = LivePreviewCallback(
        variant="taef1",
        every=1,
        save_to=tmp_path / "p.png",
        latent_height=lh,
        latent_width=lw,
    )
    packed = mx.random.normal((1, lh * lw, 64))
    cb.call_in_loop(t=0, seed=0, prompt="x", latents=packed, config=None, time_steps=None)
    out = tmp_path / "p.png"
    assert out.exists()
    assert out.stat().st_size > 100  # a truncated/empty PNG (no real image data) would red this
