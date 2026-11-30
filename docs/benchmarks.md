# Benchmarks and measured figures

The figures here come from `scripts/run_showcase.py` and the committed `_artifacts/showcase_report.json`, or from `scripts/bench_decode.py`; the full tables, side-by-side images and reproduction commands are in [COMPARISON.md](https://github.com/IonDen/mlx-taef/blob/main/COMPARISON.md). The mlx-teacache figures live on [its own benchmarks page](https://github.com/IonDen/mlx-teacache/blob/main/docs/benchmarks.md).

## Decode time and memory

- **Live previews** during long generations on Mac — the decode step itself takes ~30 ms for both TAEF1 and TAEF2 on M1 Max, versus ~0.3 s for the full VAE decode (~8–10× faster). [Watch a step-by-step decode](https://github.com/IonDen/mlx-taef/blob/main/PREVIEW.md), or see [COMPARISON.md](https://github.com/IonDen/mlx-taef/blob/main/COMPARISON.md) for the measured table and reproducer.
- **Low-memory decode** (TAEF2 peaks at ~0.59 GB peak decode memory vs ~2.8 GB for the full FLUX.2 VAE on the same latent). Decode memory figures are measured after the model loads, not for the whole process.

Median decode time per call, from the committed record (M1 Max 32 GB, 512×512). FLUX.1 rows: 2026-08-09, mflux 0.18.1, MLX 0.31.2. FLUX.2 rows: re-measured 2026-09-17, mflux 0.19.1, MLX 0.32.2 (the report's `scenario_updates`).

| Decoder | Median decode time |
|---|---|
| TAEF2 | 0.0304 s |
| TAEF1 | 0.0295 s |
| FLUX.2 VAE (full decoder) | 0.265 s |
| FLUX.1 VAE (full decoder) | 0.300 s |

Three gaps in that record. The date and versions for the FLUX.2 rows come from the report's `scenario_updates` entry, not from the rows themselves. The mlx-taef version string stored with the 2026-08-09 run, `0.7.2.dev4+ga4e5df5eb.d20260809` (a dirty tree), names a different commit than the record's `git_sha`, 28af6c5. A re-check on 2026-10-24 read 31–33 ms for the decoder step, but no result file for it is committed.

**You want live previews or low-memory FLUX decode?** You're in the right place. `mlx-taef`'s decode step takes ~30 ms on M1 Max, for either TAEF2 or TAEF1 — vs ~0.3 s for the full VAE decode, with ~4.8× lower peak decode memory (TAEF2 against the FLUX.2 VAE). Drops into mflux via `LivePreviewCallback`.

## With mlx-teacache

**You want FLUX generation itself to be faster on Apple Silicon?** You want [`mlx-teacache`](https://github.com/IonDen/mlx-teacache) — it skips redundant denoising steps when the schedule is cacheable. Its speedup figures are on [its benchmarks page](https://github.com/IonDen/mlx-teacache/blob/main/docs/benchmarks.md).

**You want both: faster generation AND live previews?** Use them together. mflux 4-step FLUX.2 Klein base 4B + TeaCache + TAEF2 previews measured 1.27× faster (7.93 s against 10.07 s) with 48% less peak memory (5.55 GB against 10.74 GB, whole process) than the same generation without TeaCache. Read that figure with these limits:

- It is the base 4B model at guidance 1.0, not a distilled Klein.
- Each arm ran once, with no warmup run first.
- TeaCache skipped 1 step.
- Part of the time and memory gain comes from bypassing mflux's compiled step, and the run does not separate that part from the skipped step. mlx-teacache's own [record for this model](https://github.com/IonDen/mlx-teacache/blob/main/docs/variants/flux2-klein-base-4b.md#recipe--defaults) shows a similar memory drop, about 10.7 to 5.5 GiB, in its no-gate run, where no step is skipped (a different recipe: 50 steps at guidance 4.0).
- The report entries for these two runs carry no timestamp or hardware of their own; COMPARISON.md attributes them to the 2026-09-17 re-run (M1 Max 32 GB, mflux 0.19.1, MLX 0.32.2), which the report records only in `scenario_updates`.

## Benchmarks

Side-by-side images + measured timings: see [COMPARISON.md](https://github.com/IonDen/mlx-taef/blob/main/COMPARISON.md).

All numbers there come from `scripts/run_showcase.py` (subprocess-per-condition bench harness) and the committed `_artifacts/showcase_report.json`. Per-rep raw arrays are preserved so reviewers can see variance, not just summary stats.

The previous v0.1.x README claim — *"~100 ms decode at 1024×1024, 50–100× faster than the full Flux VAE; ~1 GB peak vs ~9.6 GB"* — was a same-process measurement under v0.1's `tests/test_perf.py`. v0.2.0 re-measures under subprocess-per-rep with per-condition memory caps; see COMPARISON.md for the honest replacement numbers.
