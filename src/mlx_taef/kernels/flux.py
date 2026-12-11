"""FLUX.1 / FLUX.2 model kernels and their mflux latent unpacks.

FLUX 3 Image Klein previews through the TAEF2 kernel and the FLUX.2 unpack.
"""

import mlx.core as mx

from mlx_taef.kernels._conversion import DiffusersRemap
from mlx_taef.kernels._types import (
    ArchSpec,
    LatentSpec,
    MfluxBinding,
    ModelKernel,
    UnpackContext,
    WeightSource,
)

TAESD2D = ArchSpec(name="taesd2d")


def unpack_flux1_latent(latent: mx.array, ctx: UnpackContext) -> mx.array:
    """Unpack mflux's packed FLUX.1 in-loop latent into NHWC (B, lh*2, lw*2, 16) for TAEF1.

    mflux's in-loop FLUX.1 latent is PACKED `(B, lh*lw, 64)` (the denoiser operates on the
    packed form; mflux only unpacks after the loop). The pre-refactor callback's
    `shape[1] == 16` check never matched and fed the packed latent straight to TAEF1 -> a
    broken preview. This mirrors mflux `FluxLatentCreator.unpack_latents` EXACTLY
    (reshape `(1, lh, lw, 16, 2, 2)` -> transpose `(0,3,1,4,2,5)` -> `(1,16,lh*2,lw*2)`),
    then NCHW->NHWC for TAEF1.
    """
    b, sequence_length, c = latent.shape
    if c != 64:
        raise ValueError(f"Expected 64-channel packed FLUX.1 latent, got {c}")
    lh, lw = ctx.latent_height, ctx.latent_width
    expected = lh * lw
    if sequence_length != expected:
        raise ValueError(
            f"packed FLUX.1 latent length mismatch: expected {expected} from "
            f"latent_height*latent_width ({lh}*{lw}), got {sequence_length}"
        )
    x = latent.reshape(b, lh, lw, 16, 2, 2)
    x = x.transpose(0, 3, 1, 4, 2, 5)  # (b, 16, lh, 2, lw, 2)
    x = x.reshape(b, 16, lh * 2, lw * 2)
    return x.transpose(0, 2, 3, 1)  # NHWC for TAEF1


def unpack_flux2_latent(latent: mx.array, ctx: UnpackContext) -> mx.array:
    """Unpack mflux's packed FLUX.2 latent into NHWC (B, lh*2, lw*2, 32) for TAEF2.

    Unpatchify (128 -> 32 channels) + NCHW->NHWC. TAEF2 decodes the normalized latent, so the
    default (no BN stats in ctx) leaves values untouched. When ctx carries BN stats the Flux2VAE
    batch-norm inverse is applied first; that matches the full VAE's input domain, not TAEF2's,
    and scores lower against the full VAE decode. The transpose order matches mflux's own
    `Flux2LatentCreator.unpack_latents` + `Flux2VAE._unpatchify_latents`.
    """
    b, sequence_length, c = latent.shape
    if c != 128:
        raise ValueError(f"Expected 128-channel packed FLUX.2 latent, got {c}")
    lh, lw = ctx.latent_height, ctx.latent_width
    expected = lh * lw
    if sequence_length != expected:
        raise ValueError(
            f"packed FLUX.2 latent length mismatch: expected {expected} from "
            f"latent_height*latent_width ({lh}*{lw}), got {sequence_length}"
        )
    latents = latent.reshape(b, lh, lw, c).transpose(0, 3, 1, 2)
    if ctx.bn_mean is not None and ctx.bn_var is not None:
        mean = ctx.bn_mean.reshape(1, -1, 1, 1)
        std = mx.sqrt(ctx.bn_var.reshape(1, -1, 1, 1) + ctx.bn_eps)
        latents = latents * std + mean
    batch, _, h, w = latents.shape
    latents = latents.reshape(batch, 32, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3)
    latents = latents.reshape(batch, 32, h * 2, w * 2)
    return latents.transpose(0, 2, 3, 1)


TAEF1 = ModelKernel(
    name="taef1",
    arch=TAESD2D,
    conversion=DiffusersRemap(),
    latent=LatentSpec(channels=16),
    source=WeightSource(
        repo="madebyollin/taef1",
        filename="diffusion_pytorch_model.safetensors",
        revision="b1b2d00e9e440cfbf3dedb34266864da86016ceb",
        sha256="47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d",
    ),
    integration=MfluxBinding(
        # mflux 0.19.1 aliases of every FLUX.1 model (they share the FLUX.1 VAE latent).
        mflux_models=(
            "dev",
            "schnell",
            "dev-kontext",
            "dev-fill",
            "dev-redux",
            "dev-depth",
            "dev-controlnet-canny",
            "schnell-controlnet-canny",
            "dev-controlnet-upscaler",
            "dev-fill-catvton",
            "krea-dev",
            "dev-krea",
            # kept from earlier releases; not mflux registry aliases
            "flux1",
            "flux-dev",
            "flux-schnell",
        ),
        unpack=unpack_flux1_latent,
        packed_latent_downscale=16,
        mflux_model_name_prefixes=("black-forest-labs/FLUX.1-",),
    ),
    memory_cap_hint_gb=1,
)

TAEF2 = ModelKernel(
    name="taef2",
    arch=TAESD2D,
    conversion=DiffusersRemap(),
    latent=LatentSpec(channels=32),
    source=WeightSource(
        repo="madebyollin/taef2",
        filename="taef2.safetensors",
        revision="bd244ebfe4398c84fbf312a2f1c868c676b500e3",
        sha256="701d31c0ecbef3b609fe236e2e3a65ffb17f3a94237acdd771e8ea3194df557a",
    ),
    integration=MfluxBinding(
        # mflux 0.19.1 aliases of the FLUX.2 Klein family (4B, 9B, 9b-kv, base-4B, base-9B).
        mflux_models=(
            "flux2",  # kept from earlier releases; not an mflux registry alias
            "flux2-klein",
            "flux2-klein-4b",
            "klein-4b",
            "flux2-klein-9b",
            "klein-9b",
            "flux2-klein-9b-kv",
            "klein-9b-kv",
            "flux2-klein-base-4b",
            "flux2-base-4b",
            "klein-base-4b",
            "flux2-klein-base-9b",
            "flux2-base-9b",
            "klein-base-9b",
            # mflux 0.24.0 aliases of FLUX 3 Image Klein and its base model. FLUX 3 packs its
            # in-loop latent exactly like FLUX.2 Klein (mflux's `Flux3LatentCreator.pack_latents`
            # is `Flux2LatentCreator.pack_latents`: 2x2 patchify, 128 normalized channels,
            # H/16 x W/16 tokens), so the FLUX.2 unpack applies. FLUX 3 Image Klein loads the
            # same VAE file as FLUX.2-dev, Hub sha256 (read 2026-11-23, 336,213,556 bytes)
            # d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5.
            # FLUX.2 Klein ships a half-size (bf16) VAE file. On 2026-12-11 its 251 tensors
            # (black-forest-labs/FLUX.2-klein-4B, vae/diffusion_pytorch_model.safetensors) were
            # compared with Comfy-Org/Lens vae/flux2-vae.safetensors, the file with the sha256
            # above: all 251 equal after a bf16 cast (record in the repository at
            # _artifacts/compare_vae_values/result.json). FLUX.2-dev's own file was not
            # compared. One 512x512 FLUX 3 Image Klein image's final latent was compared with
            # the full FLUX 3 VAE (figures in COMPARISON.md). The base model shares that VAE
            # and latent layout; no image from the base model was measured.
            "flux3-image-klein",
            "flux3-klein",
            "flux3",
            "flux-3-image-klein",
            "flux3-image-klein-base",
            "flux3-klein-base",
            "flux3-base",
            "flux-3-image-klein-base",
        ),
        unpack=unpack_flux2_latent,
        packed_latent_downscale=16,
        # The FLUX 3 prefix also claims `black-forest-labs/flux-3-image-klein-base`.
        mflux_model_name_prefixes=(
            "black-forest-labs/FLUX.2-klein",
            "black-forest-labs/flux-3-image-klein",
        ),
    ),
    memory_cap_hint_gb=2,
    midblock_gn=True,
)
