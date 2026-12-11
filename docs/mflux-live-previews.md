# mflux live previews

<p align="center">
  <img src="https://raw.githubusercontent.com/IonDen/mlx-taef/main/docs/assets/live-preview.gif" alt="Side-by-side animated GIF: TAEF1 per-step live previews animating on the left against the finished full-VAE decode held static on the right, with a step-count caption." width="100%">
</p>

TAEF1 per-step previews (left) next to the final full-VAE decode (right), from a FLUX.1-dev
generation at 768x768, 26 steps, seed 20, prompt "anime key visual, a lone warrior in a tattered
cloak holding an oversized greatsword, standing in an overgrown ruined city, dramatic backlight,
volumetric light, highly detailed, cinematic, studio anime style", captured on an M1 Max with
`LivePreviewCallback` registered every step. Reproduce it: adapt [`examples/mflux_live_preview.py`](https://github.com/IonDen/mlx-taef/blob/main/examples/mflux_live_preview.py)
(the runnable starting point for wiring up `LivePreviewCallback`) to those parameters, which writes
a numbered preview-frame gallery plus the final image, then assemble the GIF with:

```
uv run python scripts/make_preview_gif.py \
    --frames-dir <run-output> \
    --frames-glob "*_step*.png" \
    --final <final.png> \
    --out docs/assets/live-preview.gif \
    --panel-width 320
```

<p align="center">
  <img src="https://raw.githubusercontent.com/IonDen/mlx-taef/main/docs/assets/taef1-live-preview.gif" alt="Looping animated GIF of the same TAEF1 live-preview frames playing through and holding on the final decode, single panel." width="40%">
</p>

The same capture as a compact, single-panel loop: the previews play through, then hold on the
final frame.

Wiring the callback into a generation looks like this (FLUX.2 Klein shown; the GIFs above use
FLUX.1-dev, which resolves to TAEF1, with the parameters noted):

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

TAEF2 decodes the latent exactly as mflux hands it to the callback, so the model and a save path are all the configuration it needs. `flux=model` picks the matching tiny decoder from the model's mflux config (the FLUX.1, FLUX.2 Klein, FLUX 3 Image Klein, Z-Image, Qwen-Image and Krea 2 families), and `variant=` overrides it. A model outside those families raises at construction and names the override. A model that offers its prediction of the finished image (Krea 2 today) gets that decoded instead of the noisy in-loop latent, so its previews are recognizable from the first step; `preview_source="latents"` turns this off. Releases before 0.8.2 also read the Flux2VAE batch-norm statistics from `flux=model` and applied the VAE's inverse normalization before decoding. Measured against the full VAE that made previews worse (SSIM 0.59 against 0.92 on the same latent, with crushed shadows and oversaturated color), so it is off by default. `auto_bn=True` with `flux=model`, or explicit `bn_mean=` / `bn_var=`, still turn it on and log a warning. `callback.resolved_bn` reports which path is active: `"none"`, `"auto"` or `"explicit"`.

For a FLUX 3 edit with a single reference image, the preview shows the full canvas, while mflux crops the final image.

Preview failures default to `on_error="disable"`: the callback logs one warning, stops previewing for the rest of that generation, and lets mflux finish the image. Use `on_error="raise"` when an integration or test needs fail-fast behavior. Calling the same callback in a later generation resets the disabled state.

See [manual-verification.md](https://github.com/IonDen/mlx-taef/blob/main/docs/manual-verification.md) for the full verification recipe.
