# mlx-taef

<p align="center">
  <img src="https://raw.githubusercontent.com/IonDen/mlx-taef/main/docs/assets/mlx-taef-logo.png" alt="mlx-taef" width="100%">
</p>

[![PyPI version](https://img.shields.io/pypi/v/mlx-taef.svg)](https://pypi.org/project/mlx-taef/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://pypi.org/project/mlx-taef/)
[![License: MIT](https://img.shields.io/pypi/l/mlx-taef.svg)](https://github.com/IonDen/mlx-taef/blob/main/LICENSE)

Image models such as FLUX show nothing until the last of many steps. `mlx-taef` is a set of tiny decoders, written for [MLX](https://github.com/ml-explore/mlx) on Apple Silicon, that turn the model's in-progress data (its latent) into a viewable picture at any step.

You need it if you generate images with mflux, the MLX image-generation tool, and want to watch them form.

- Preview an mflux generation every few steps.
- Decode in ~30 ms where the model's full decoder (its VAE) takes ~0.3 s ([M1 Max, 512×512; TAEF1 2026-08-09, TAEF2 2026-09-17](https://github.com/IonDen/mlx-taef/blob/main/docs/benchmarks.md)).
- Decode in a fraction of the full decoder's memory by calling the small decoder directly ([`decode_flux_latent.py`](https://github.com/IonDen/mlx-taef/blob/main/examples/decode_flux_latent.py)), not the preview.
- Work with FLUX.1, FLUX.2 Klein, FLUX 3 Image Klein, Z-Image, Qwen-Image, Krea 2 and Stable Diffusion ([Variants](https://github.com/IonDen/mlx-taef#variants)).

```bash
pip install mlx-taef
```

```python
import mlx.core as mx
from mlx_taef import TAEF2

taef = TAEF2.from_pretrained()              # downloads + converts on first call
img = taef.decode(latents)                  # NHWC float in [0, 1]
img_uint8 = taef.decode_image(latents)      # uint8 NHWC ready for PIL
```

## Which library do I need?

- Live previews or low-memory decode: this library.
- Faster generation itself: [`mlx-teacache`](https://github.com/IonDen/mlx-teacache), which skips redundant denoising steps when the schedule is cacheable. Its [benchmarks page](https://github.com/IonDen/mlx-teacache/blob/main/docs/benchmarks.md) has its figures.
- Both: use them together. The [benchmarks page](https://github.com/IonDen/mlx-taef/blob/main/docs/benchmarks.md) has the measured combination.

## Install

```bash
pip install mlx-taef
# With the mflux preview callback:
pip install "mlx-taef[mflux]"
```

Or with `uv`:

```bash
uv add mlx-taef
# With mflux:
uv add "mlx-taef[mflux]"
```

Pin an exact version in a project that needs reproducibility:

```bash
pip install "mlx-taef==0.10.0"
```

Verify the install:

```bash
mlx-taef --help
```

What to know before you install:

- Python 3.11 or newer, and Apple Silicon (`mlx` itself runs only on Apple Silicon). Python 3.10 users stay on mlx-taef 0.8.4, or move to Python 3.11 or newer.
- The first `from_pretrained()` call, and creating a `LivePreviewCallback`, download the weights and convert them to MLX. Later calls reuse the cached copy. A failure during that download or conversion is not covered by `on_error`.
- The base install pulls in no PyTorch. The `mflux` extra does, because mflux depends on it. In this repository, `torch` is used only to generate test fixtures.
- The `mflux` extra accepts mflux 0.24 and every later release, with no upper bound. A CI job tests the newest mflux every Monday, and mlx-taef is changed only when something breaks. Tested up to mflux 0.25.0.
- Pillow 13 or newer is required wherever mlx-taef needs Pillow; older releases are affected by [GHSA-5x8w-8jj5-q52h](https://github.com/advisories/GHSA-5x8w-8jj5-q52h).

## Live previews with mflux

Register `LivePreviewCallback` on an mflux model and it saves a preview image every `every` steps (FLUX.2 Klein shown):

```python
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2 import Flux2Klein
from mlx_taef.integrations.mflux import LivePreviewCallback

model = Flux2Klein(quantize=4, model_config=ModelConfig.flux2_klein_base_4b())
preview = LivePreviewCallback(
    flux=model,  # the variant (here TAEF2) is inferred from the model; pass variant= to override
    every=5,
    save_to="preview.png",
    # latent_height / latent_width are auto-detected from the generation config;
    # pass both only if you want to override.
)
model.callbacks.register(preview)
model.generate_image(
    prompt="a red apple on a wooden table",
    num_inference_steps=25,
    width=512,
    height=512,
    seed=42,
)
```

What decides whether the picture is right:

- `flux=model` picks the matching decoder from the model's mflux config (the FLUX.1, FLUX.2 Klein, FLUX 3 Image Klein, Z-Image, Qwen-Image and Krea 2 families). `variant=` overrides it. A model outside those families raises when the callback is created, before the preview decoder loads, and names the override. Forcing `variant=` on a model outside those families can give a wrong picture with no error.
- TAEF2 decodes the latent exactly as mflux hands it to the callback. When you passed `flux=model`, versions before 0.8.2 applied the Flux2 VAE's batch-norm inverse first, and previews came out dark and oversaturated. It is off by default; `auto_bn=True` with `flux=model`, or explicit `bn_mean=` / `bn_var=`, turn it on and log a warning.
- A model that offers its prediction of the finished image (Krea 2 today) gets that decoded instead of the noisy in-loop latent. `preview_source="latents"` turns this off.
- If a preview fails, the callback by default logs one warning, stops previewing for that generation, and lets mflux finish the image. Pass `on_error="raise"` to fail fast. The next generation starts previewing again.
- Previews are approximate. mflux still makes the final image with its full decoder.

Frame-by-frame GIFs, the command that builds them, and how the callback picks its decoder and handles errors are on the [mflux live previews page](https://github.com/IonDen/mlx-taef/blob/main/docs/mflux-live-previews.md). [EXAMPLES.md](https://github.com/IonDen/mlx-taef/blob/main/EXAMPLES.md) holds captured frames, final images and, for most models, the measured gain, with runnable scripts in [`examples/`](https://github.com/IonDen/mlx-taef/tree/main/examples).

## Variants

mlx-taef ports madebyollin's TAESD family of tiny autoencoders to MLX, plus a port of taew2.1 for Qwen-Image and Krea 2. All share one API.

| Variant | latent_channels | For | HF source |
|---|---|---|---|
| `TAESD` | 4 | Stable Diffusion 1.x | [madebyollin/taesd](https://huggingface.co/madebyollin/taesd) |
| `TAESDXL` | 4 | Stable Diffusion XL | [madebyollin/taesdxl](https://huggingface.co/madebyollin/taesdxl) |
| `TAEF1` | 16 | FLUX.1 | [madebyollin/taef1](https://huggingface.co/madebyollin/taef1) |
| `TAEF2` | 32 | FLUX.2 Klein, FLUX 3 Image Klein | [madebyollin/taef2](https://huggingface.co/madebyollin/taef2) |
| `ZImage` | 16 | Z-Image / Z-Image-Turbo (shares the FLUX.1 16-ch latent contract) | reuses [madebyollin/taef1](https://huggingface.co/madebyollin/taef1) |
| `QwenImage` | 16 | Qwen-Image / Qwen-Image-Edit (Wan 2.1 VAE 16-ch latent) | [ionden/taew2.1](https://huggingface.co/ionden/taew2.1) |
| `Krea2` | 16 | Krea 2 Turbo (generates on the Qwen-Image stack, shares its Wan 2.1 VAE) | reuses [ionden/taew2.1](https://huggingface.co/ionden/taew2.1) |

The usual way to load a model is its class, as in `TAEF2.from_pretrained()`. You can also pick one by name from `mlx_taef.kernels.KERNELS`: replace `"taef2"` below with any other key. The first run downloads the weights and keeps the converted copy. Leave out `encoder_path` if you only decode.

```python
from mlx_taef import Taef
from mlx_taef.download import get_or_convert
from mlx_taef.kernels import KERNELS

kernel = KERNELS["taef2"]
model = Taef.from_kernel(
    kernel,
    decoder_path=get_or_convert(kernel, role="decoder"),
    encoder_path=get_or_convert(kernel, role="encoder"),
)
```

## Status

**v0.10.0 — released on PyPI** (2026-12-11). mflux's FLUX 3 Image Klein models now get live previews, decoded by TAEF2. Older releases are in the [release history](https://github.com/IonDen/mlx-taef/blob/main/docs/release-history.md).

## More

- [Benchmarks](https://github.com/IonDen/mlx-taef/blob/main/docs/benchmarks.md) and the side-by-side images and timings in [COMPARISON.md](https://github.com/IonDen/mlx-taef/blob/main/COMPARISON.md).
- [Release history](https://github.com/IonDen/mlx-taef/blob/main/docs/release-history.md), the [CHANGELOG](https://github.com/IonDen/mlx-taef/blob/main/CHANGELOG.md) and the [ROADMAP](https://github.com/IonDen/mlx-taef/blob/main/ROADMAP.md).
- Research note: [The latent in the callback is not the latent the decoder wants](https://github.com/IonDen/mlx-taef/blob/main/docs/papers/the-latent-in-the-callback-is-not-the-latent-the-decoder-wants.md) reads nine mflux image models and shows that a shared VAE does not mean a shared latent layout.

Questions and results go to [GitHub Discussions](https://github.com/IonDen/mlx-taef/discussions); bugs go to [Issues](https://github.com/IonDen/mlx-taef/issues).

## License

MIT. Mirrors upstream [madebyollin/taesd](https://github.com/madebyollin/taesd) license. Pretrained weights belong to their respective authors (madebyollin).

## Acknowledgements

- [madebyollin](https://github.com/madebyollin) for the upstream TAESD-family models and weights.
- [Apple ML Explore](https://github.com/ml-explore/mlx) for MLX.
- [mflux-community/mflux](https://github.com/mflux-community/mflux) for the MLX-native FLUX runner this library integrates with.

## Sister projects

Other MLX libraries for Apple Silicon:

- [mlx-teacache](https://github.com/IonDen/mlx-teacache) — TeaCache residual caching to skip redundant FLUX denoising steps.
- [mlx-model-doctor](https://github.com/IonDen/mlx-model-doctor) — validate an MLX / Hugging Face model repo before you load it (config, tokenizer, safetensors, memory).
- [mlx-quant-fidelity](https://github.com/IonDen/mlx-quant-fidelity) — measure how much quality a quantization costs (KL divergence, top-token flips, perplexity delta).

---

By Denis Ineshin · [ineshin.space](https://ineshin.space)
