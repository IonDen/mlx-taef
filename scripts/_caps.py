"""Shared bench-harness cap constants.

`FULL_VAE_CAP_GB` is used by `scripts/run_showcase.py` and
`scripts/bench_decode.py` workers when running the full mflux VAE as the
baseline condition. Per-condition cap policy: TAEF workers use the
variant's `memory_cap_hint_gb`, read with
`mlx_taef._memory_caps.get_memory_cap_hint`; full-VAE workers use this
constant.
"""

# Per-flux-variant cap for the full-VAE baseline workers.
# Klein-base-4b full VAE peaks at ~9.6 GB on M1 Max; 12 GB gives headroom.
# Flux.1-dev VAE is smaller (~4-5 GB observed); 6 GB is adequate.
FULL_VAE_CAP_GB: dict[str, int] = {
    "flux1-dev": 6,
    "flux2-klein-base-4b": 12,
    # Z-Image full-model peak measured at 2.03 GB; 4 GB gives ~2 GB headroom.
    "z-image-turbo": 4,
}
