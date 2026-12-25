"""What LivePreviewCallback leaves behind when mflux ends the denoising loop early.

mflux's own registry, generation context and config run here, and every preview is a real TAEF2
decode of a tiny latent. There is no transformer: each step's latent is prepared up front, and a
different one per step, so a preview's pixels say which step it came from.

The stop and the model's loop around the hooks (`_denoise`) are simulated. A stop reaches the loop
by one of two routes, and both end in mflux's StopImageGenerationException:

- ctrl-c: KeyboardInterrupt is raised in a step, and the model's loop catches it, runs the interrupt
  hooks and raises. Every mflux works this way. `_denoise` raises it at the start of a step; a
  Ctrl-C that lands inside a preview write is covered in `test_preview_write.py`.
- stop-request: the generation context finds a pending request through mflux's `ShutdownState` at
  the next step, runs the interrupt hooks and raises. mflux's own commands stop this way on
  SIGTERM. An mflux without `mflux.callbacks.shutdown_state` has no such route, so those cases skip.

Steps count from 0 here and from 1 in mflux's messages: step 3 of 6 is "step 4/6" there.
"""

import importlib.util
import logging
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

pytest.importorskip("mflux")

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.utils.exceptions import StopImageGenerationException
from PIL import Image

from mlx_taef import TAEF2
from mlx_taef.integrations.mflux import LivePreviewCallback, unpack_flux2_latent

_needs_stop_requests = pytest.mark.skipif(
    importlib.util.find_spec("mflux.callbacks.shutdown_state") is None,
    reason="this mflux has no mflux.callbacks.shutdown_state: Ctrl-C is the only stop",
)


class _Stop:
    """A stop, with the two members a generation context reaches through mflux's `ShutdownState`."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.cancelled = False

    def check_cancelled(self, *, step: int | None = None, total_steps: int | None = None) -> None:
        if self.cancelled:
            where = "" if step is None else f" at step {step + 1}/{total_steps}"
            raise StopImageGenerationException(f"Stopping image generation{where}")


@pytest.fixture
def stop(request: pytest.FixtureRequest) -> Iterator[_Stop]:
    """The stop for the route the test names; only a stop-request is known to mflux beforehand."""
    pending = _Stop(request.param)
    if pending.route == "ctrl-c":
        yield pending
        return
    from mflux.callbacks.shutdown_state import ShutdownState

    previous = ShutdownState.activate(pending)
    try:
        yield pending
    finally:
        ShutdownState.deactivate(previous)


@pytest.fixture
def decoder(monkeypatch: pytest.MonkeyPatch) -> TAEF2:
    """TAEF2 from the committed decoder weights, also served to the callback: no download."""
    converted = Path(__file__).parent / "converted" / "taef2_decoder.safetensors"
    real_taef2 = TAEF2.from_pretrained_local(converted)
    monkeypatch.setattr(TAEF2, "from_pretrained", classmethod(lambda cls, **kw: real_taef2))
    return real_taef2


def _step_latents(steps: int, *, first_key: int = 0) -> list[mx.array]:
    """One packed FLUX.2 latent of a 64x64 image per step, each different."""
    return [mx.random.normal((1, 16, 128), key=mx.random.key(first_key + t)) for t in range(steps)]


def _denoise(
    registry: CallbackRegistry,
    latents: list[mx.array],
    stop: _Stop,
    *,
    stop_before: int | None = None,
) -> None:
    """One generation, in the shape of the denoising loop in mflux's model classes."""
    config = Config(
        model_config=ModelConfig.flux2_klein_base_4b(),
        num_inference_steps=len(latents),
        height=64,
        width=64,
    )
    ctx = registry.start(seed=42, prompt="p", config=config)
    ctx.before_loop(latents[0])
    for t in config.time_steps:
        try:
            if t == stop_before:
                stop.cancelled = True
            if stop.cancelled and stop.route == "ctrl-c":
                raise KeyboardInterrupt
            ctx.in_loop(t, latents[t])
            mx.eval(latents[t])
        except KeyboardInterrupt:
            ctx.interruption(t, latents[t])
            raise StopImageGenerationException(
                f"Stopping image generation at step {t + 1}/{config.num_inference_steps}"
            ) from None
    ctx.after_loop(latents[-1])


def _picture(decoder: TAEF2, latent: mx.array) -> np.ndarray:
    nhwc = unpack_flux2_latent(latent, latent_height=4, latent_width=4)
    return np.array(decoder.decode_image(nhwc)[0])


def _pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


@pytest.mark.parametrize(
    ("stop", "requested", "lands_at"),
    [
        pytest.param("ctrl-c", "between-steps", "at step 5/6", id="ctrl-c-between-steps"),
        pytest.param("ctrl-c", "while-writing", "at step 4/6", id="ctrl-c-while-writing"),
        pytest.param(
            "stop-request",
            "while-writing",
            "at step 4/6",
            id="stop-request-while-writing",
            marks=_needs_stop_requests,
        ),
    ],
    indirect=["stop"],
)
def test_a_stopped_run_keeps_the_last_preview_written(
    requested: str,
    lands_at: str,
    decoder: TAEF2,
    stop: _Stop,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With `every=2` the last preview before the stop is step 2's. A stop between steps lands at
    step 4, which would have written the next preview. One requested while step 2's preview is being
    written lands at step 3: mflux looks for a stop-request there, and for ctrl-c the test raises
    KeyboardInterrupt there rather than inside the write.

    Catches, in every case: previews written only at the end of the loop, which a stopped run never
    reaches; an interrupt hook that writes the stopped step's latent over the preview, or that
    rejects mflux's arguments and replaces mflux's exception with its own. Only between-steps: an
    interrupt hook that runs the in-loop hook once more. Only while-writing: a write put off to the
    next step. Only stop-request: a write given up because a stop is pending."""
    target = tmp_path / "p.png"
    callback = LivePreviewCallback(variant="taef2", every=2, save_to=target)
    registry = CallbackRegistry()
    registry.register(callback)
    latents = _step_latents(6)

    if requested == "while-writing":
        real_save = Image.Image.save
        writes = 0

        def _save_as_the_stop_arrives(
            self: Image.Image, fp: object, format: object = None, **params: object
        ) -> None:
            nonlocal writes
            writes += 1
            if writes == 2:  # step 0's preview is the first write, step 2's the second
                stop.cancelled = True
            real_save(self, fp, format, **params)  # type: ignore[arg-type]

        monkeypatch.setattr(Image.Image, "save", _save_as_the_stop_arrives)

    # `match` checks the step the stop landed at, not the wording of the message.
    with (
        caplog.at_level(logging.WARNING, logger="mlx_taef"),
        pytest.raises(StopImageGenerationException, match=lands_at),
    ):
        _denoise(registry, latents, stop, stop_before=4 if requested == "between-steps" else None)

    assert [r.getMessage() for r in caplog.records if r.name.startswith("mlx_taef")] == []
    assert [p.name for p in tmp_path.iterdir()] == ["p.png"]
    assert np.array_equal(_pixels(target), _picture(decoder, latents[2]))
    assert callback.saved_paths == [target, target]


_SINGLE_FILE = ({"every": 2}, ["p.png", "p.png"], {"p.png": 2})
_NUMBERED_FRAMES = (
    {"numbered_frames": True},
    ["p_step00.png", "p_step01.png", "p_step02.png", "p_step03.png"],
    {"p_step00.png": 0, "p_step01.png": 1, "p_step02.png": 2, "p_step03.png": 3},
)


@pytest.mark.parametrize(
    ("stop", "options", "expected_writes", "expected_files"),
    [
        pytest.param("ctrl-c", *_SINGLE_FILE, id="ctrl-c-single-file"),
        pytest.param("ctrl-c", *_NUMBERED_FRAMES, id="ctrl-c-numbered-frames"),
        pytest.param(
            "stop-request",
            *_SINGLE_FILE,
            id="stop-request-single-file",
            marks=_needs_stop_requests,
        ),
    ],
    indirect=["stop"],
)
def test_the_run_after_a_stopped_one_starts_its_previews_afresh(
    options: dict[str, object],
    expected_writes: list[str],
    expected_files: dict[str, int],
    decoder: TAEF2,
    stop: _Stop,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The first run is stopped at step 3, after a preview that could not be decoded switched
    previews off at step 2. The second run, four steps on the same callback, must look like a first
    one: `expected_files` maps each file to the step of the second run it shows.

    Catches: the step count, the list of saved paths or the switched-off state cleared in the
    end-of-loop hook, which a stopped run never reaches, or not cleared at all; an interrupt hook
    that marks the callback as stopped, with nothing clearing the mark for the next run. Only
    stop-request: such a mark set only when a request is pending in mflux's `ShutdownState`."""
    callback = LivePreviewCallback(
        variant="taef2",
        save_to=tmp_path / "p.png",
        **options,  # type: ignore[arg-type]
    )
    registry = CallbackRegistry()
    registry.register(callback)

    first = _step_latents(6)
    first[2] = mx.zeros((1, 15, 128))  # one token short of a 64x64 image: cannot be unpacked
    with (
        caplog.at_level(logging.WARNING, logger="mlx_taef"),
        pytest.raises(StopImageGenerationException, match="at step 4/6"),
    ):
        _denoise(registry, first, stop, stop_before=3)
    assert "live preview failed at step 2" in caplog.text
    assert callback.saved_paths != []

    stop.cancelled = False
    second = _step_latents(4, first_key=100)
    _denoise(registry, second, stop)

    assert [p.name for p in callback.saved_paths] == expected_writes
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(expected_files)
    for name, step in expected_files.items():
        assert np.array_equal(_pixels(tmp_path / name), _picture(decoder, second[step])), name
