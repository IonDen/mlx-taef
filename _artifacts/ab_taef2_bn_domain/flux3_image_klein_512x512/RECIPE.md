# FLUX 3 Image Klein recipe

These files measure TAEF2 previews on a real FLUX 3 Image Klein generation. The latent,
`flux3_image_klein.safetensors`, comes from the distilled FLUX 3 Image Klein checkpoint at 512 × 512:
prompt "a red apple on a wooden table", seed 42, 16 steps, no guidance, bf16 weights. Its sha256 is
`e29d4c06403e13afc371eb9c74eb6b4c1948479b571405549d76c5cdc1e97ed5`. The sidecar
`flux3_image_klein.safetensors.sha256` holds the same value, and every result file here records it.
To check your copy, run `shasum -a 256 -c flux3_image_klein.safetensors.sha256` in this directory.

## Re-score the committed latent

You don't need the full model for this. The reference decode reads only the VAE files of the
checkpoint (about 336 MB), and the FLUX.2 row reads only the FLUX.2 Klein 4B VAE file (about 168 MB).
The FLUX 3 repository is gated on the Hugging Face Hub: accept its licence on the model page and
log in with `hf auth login` first. Then download both at the revisions these results used:

```
hf download black-forest-labs/flux-3-image-klein \
    --revision 8454017f9ebaada30c998fccd9f67a80c7580f68 --include "vae/*"
hf download black-forest-labs/FLUX.2-klein-4B \
    --revision e7b7dc27f91deacad38e78976d1f2b499d76a294 --include "vae/*"
```

Then, from the repository root:

```
WORK=$(mktemp -d)
HF_HUB_OFFLINE=1 uv run --all-groups python scripts/ab_taef2_bn_domain.py \
    --reference-quantize bf16 --flux3-reference vae-only \
    --latent _artifacts/ab_taef2_bn_domain/flux3_image_klein_512x512/flux3_image_klein.safetensors \
    --latent tests/fixtures/showcase_latents/flux2_klein_base_4b.safetensors \
    --out-dir "$WORK/ab"
```

`--all-groups` brings in mflux and the LPIPS scorer (torch and lpips). LPIPS fetches torchvision's
AlexNet weights the first time it runs. `HF_HUB_OFFLINE=1` keeps the Hugging Face Hub out of the
run, so a VAE file missing from your local cache stops it with an error instead of starting a
download. The script prints the scores and writes the same seven files per latent
that sit in this directory. On MLX 0.32.5 and mflux 0.24.0 you should get the top-level figures
below. Another MLX version can move the reference image slightly (see the two runs).

## Capture the latent again

You only need this to make the latent yourself. It needs the whole checkpoint: mflux
downloads about 19 GiB (transformer, text encoder and VAE) at the revision it pins. Our capture
peaked at about 19.4 GiB of MLX memory (active plus cache) on a 32 GB M1 Max. That figure was read
from the run's output; no result file for the capture is committed.

```
WORK=$(mktemp -d)
uv run --all-groups python scripts/_capture_latent.py --variant flux3-image-klein \
    --quantize bf16 --out-dir "$WORK"
```

The prompt, seed, size and step count are the script's defaults for this variant. The script
refuses a guidance value for FLUX 3 Image Klein, because the distilled checkpoint runs without one.
It writes `flux3_image_klein.safetensors` and its `.sha256`. The committed latent was captured on
MLX 0.32.2 with mflux 0.24.0, as read from the run's output (the same run wrote the records in
`mlx-0.32.2/`). A capture on another MLX version or another chip may not match it bit
for bit, so compare the sha256 before you compare scores.

## What each file is

Each run scores two latents. `<stem>` is `flux3_image_klein` for this latent and
`flux2_klein_base_4b` for the committed FLUX.2 Klein base 4B fixture
(`tests/fixtures/showcase_latents/flux2_klein_base_4b.safetensors`, 4 steps), scored in the same run
for comparison.

- `<stem>.vanilla_vae.png`: the reference image, decoded with the full VAE in bf16 and low-memory
  decode mode. Its `.json` records how it was built: the VAE repository, revision and file sha256,
  plus versions, timing and memory.
- `<stem>.identity.png` and `.json`: TAEF2 on the latent exactly as mflux hands it to a preview
  callback. This is what mlx-taef does by default since v0.8.2.
- `<stem>.bn_inverse.png` and `.json`: TAEF2 after the batch-norm inverse is applied to the latent,
  the default up to v0.8.1.
- `<stem>.report.json`: SSIM and LPIPS of both TAEF2 images against the reference, the verdict, and
  the environment of the run.
- `flux3_image_klein.safetensors` and `.sha256`: the latent, shared by both runs.

## The two runs

The top level holds the published figures. `mlx-0.32.2/` holds the first measurement of the same
latent, kept as a record. Both ran on an Apple M1 Max (32 GB) with mflux 0.24.0 and Python 3.13.12.

| Run | Reference built from | FLUX 3 identity | FLUX 3 bn_inverse | FLUX.2 identity | FLUX.2 bn_inverse |
|---|---|---|---|---|---|
| top level, MLX 0.32.5, 2026-12-11 11:51 UTC | VAE files only | 0.8847 / 0.0397 | 0.6564 / 0.2354 | 0.9205 / 0.0594 | 0.5877 / 0.2404 |
| `mlx-0.32.2/`, MLX 0.32.2, 2026-12-11 08:12 UTC | whole FLUX 3 model | 0.8848 / 0.0396 | 0.6562 / 0.2361 | 0.9203 / 0.0592 | 0.5877 / 0.2397 |

Each cell is SSIM (higher is closer) / LPIPS (lower is closer) against that run's reference. The
FLUX.2 columns are the FLUX.2 Klein base 4B fixture; its reference is the FLUX.2 Klein 4B VAE file in
both runs. "bf16" here means the VAE's bf16 weights, unquantized; the records write
`"quantize": null` for it.

The TAEF2 images are byte-identical between the two runs. Only the two reference images changed.
The reference moved between MLX 0.32.2 and 0.32.5; the release notes in between change compiled
`sigmoid` (used through `nn.silu`), the precision of constants in compiled kernels, and fast
scaled-dot-product attention on M1 and M2 (the Metal threadgroup fixes in 0.32.4 and 0.32.5). The
full VAE uses all three, while TAEF2 uses no sigmoid and no attention and its only compiled
constant is the 0 in ReLU, which is exact at any precision; we did not test the causes apart.

Building the reference from the VAE files alone gives the same image as building the whole model.
Run on MLX 0.32.2 against this latent, it produced a PNG byte for byte equal to
`mlx-0.32.2/flux3_image_klein.vanilla_vae.png`. No record of that check is committed. Its two
sha256 values were equal:
`94c2675ea41430b9744e01d7f7a9b5e57f244ccc7b9efee09d897e390634be29` for the VAE-files-only PNG and
`94c2675ea41430b9744e01d7f7a9b5e57f244ccc7b9efee09d897e390634be29` for the committed one.

## Provenance

Both records name development commits that are not on `main`: `a85817b` for the MLX 0.32.2 run,
`090db6e` for the MLX 0.32.5 run. At both commits, the source under `src/` differs from v0.10.0
only in docstrings and comments. The TAEF2 images are byte-identical between the clean MLX 0.32.2
run and the MLX 0.32.5 run.

The MLX 0.32.5 run had uncommitted changes in seven files, listed under `git_dirty_files` in every
record: the three scripts below, `src/mlx_taef/api.py`, `src/mlx_taef/integrations/mflux.py`,
`src/mlx_taef/kernels/flux.py` and `uv.lock`. The three `src` files differed from `090db6e` in
docstrings and comments only. These are the `git hash-object` values of the scripts the run used,
next to the ones in v0.10.0, which you can compare with your checkout. The run's versions of
`ab_taef2_bn_domain.py` (`1ee650f8…`) and `_capture_latent.py` (`04efbb96…`) are in no commit on
any branch.

```
run                                       v0.10.0
1ee650f8f8c771cb09f35daa4cd050b629c5b97b  a1d15d52ea9f30f67f9d0e732123b75e4df5f0a1  scripts/ab_taef2_bn_domain.py
04efbb969b7379ba813d983910d0b21120683a10  3d10b7c1699bf6b26855e04bd79fac3b7dbeaeaa  scripts/_capture_latent.py
cebedd7900591bef2c470d97a91409b43a24a9d0  cebedd7900591bef2c470d97a91409b43a24a9d0  scripts/bench_decode.py
```

- `scripts/ab_taef2_bn_domain.py`: v0.10.0 changes the check that decides whether a finished unit
  is reused, plus docstrings. It now runs a reference unit again when the recorded reference was
  built at another precision or source than the one asked for. The committed results were written
  into empty output folders, so no unit was reused.
- `scripts/_capture_latent.py`: v0.10.0 changes only its docstring.
- `scripts/bench_decode.py`: identical.

The MLX 0.32.2 run, which also captured the latent, ran from a clean tree. Its
`scripts/_capture_latent.py` (blob `b63a6ce57a543240a8db6d497d814d78c2a2db6e`) differs from the
v0.10.0 one in its docstring and in one more check: the v0.10.0 script also refuses a guidance
override for Z-Image-Turbo. Its two scoring scripts are older versions that built the FLUX 3
reference from the whole model; the VAE-files-only reference came later. The byte-equal check above
shows that on MLX 0.32.2 both ways give the same FLUX 3 reference image.
