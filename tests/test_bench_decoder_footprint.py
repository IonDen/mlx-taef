"""Tests for scripts/bench_decoder_footprint.py.

No test reads a real weight file, a model cache or starts a real unit: TAEF2 is a small fake, and
the full VAE is mflux's own class with a small decoder and random weights. The footprint reader
itself runs for real, on a process the test starts.
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import scripts.ab_taef2_bn_domain as ab
import scripts.bench_decode as bench
import scripts.bench_decoder_footprint as fp
import scripts.compare_vae_values as values
import scripts.run_showcase as rs
from mlx.utils import tree_flatten
from PIL import Image

from mlx_taef.errors import TaefError
from mlx_taef.kernels import KERNELS

_ROOT = Path(__file__).resolve().parent.parent
_GIB = 1024**3
_MIB = 1024**2
_ENV: dict[str, Any] = {
    "git_commit": "aaaa1111",
    "git_dirty": False,
    "git_dirty_digest": None,
    "mlx": "0.32.5",
    "mflux": "0.25.0",
    "mlx-taef": "0.10.1",
    "hardware": {"chip": "Apple M1 Max", "ram_gb": 32, "os": "Darwin 27", "python_version": "3.13"},
}


class _FakeDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.zeros((2, 2), dtype=mx.float16)


class _FakeTAEF2:
    def __init__(self) -> None:
        self.decoder = _FakeDecoder()

    @classmethod
    def from_pretrained(cls, **kwargs: object) -> "_FakeTAEF2":
        return cls()

    def decode_image(self, latents: mx.array) -> mx.array:
        return mx.zeros((1, 32, 48, 3), dtype=mx.uint8)


@pytest.fixture(scope="session")
def small_vae(tmp_path_factory: pytest.TempPathFactory) -> tuple[type, Path]:
    """mflux's Flux2VAE with a small decoder, and a snapshot folder with its bf16 weights.

    The two parts a decode does not use, `encoder` and `quant_conv`, are 16 MiB each: far more
    than everything else, so evaluating either shows in MLX's peak.
    """
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    class _SmallVAE(Flux2VAE):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(decoder_block_out_channels=(32, 32, 32, 32))
            self.encoder = nn.Linear(1024, 8192, bias=False)
            self.quant_conv = nn.Linear(1024, 8192, bias=False)

    mx.random.seed(7)
    vae = _SmallVAE()
    vae.bn.running_mean = mx.random.normal((128,))
    vae.bn.running_var = mx.random.uniform(0.5, 2.0, (128,))
    vae.set_dtype(mx.bfloat16)
    snapshot = tmp_path_factory.mktemp("hub") / "e7b7"
    (snapshot / "vae").mkdir(parents=True)
    # The metadata mflux writes into a model it saves; its loader then needs no key mapping.
    mx.save_safetensors(
        str(snapshot / "vae" / "small.safetensors"),
        dict(tree_flatten(vae.parameters())),
        metadata={"mflux_version": "0.25.0", "quantization_level": "None"},
    )
    return _SmallVAE, snapshot


class _FakeWatchdog:
    policy: ClassVar[dict[str, object]] = {
        "ceiling_bytes": 28 * _GIB,
        "cache_limit_bytes": 6 * _GIB,
        "wall_budget_s": 270.0,
    }
    observed: ClassVar[dict[str, object]] = {
        "peak_total_memory_bytes": 77,
        "peak_cache_memory_bytes": 33,
        "samples": 4,
    }

    def stop(self) -> None:
        pass


def _refuse_build(*args: object, **kwargs: object) -> None:
    raise AssertionError("a test reached a real model build")


@pytest.fixture(autouse=True)
def limits(monkeypatch: pytest.MonkeyPatch, small_vae: tuple[type, Path]) -> list[dict[str, Any]]:
    """Replace every model and process-wide limit; return the limits each worker asked for."""
    from mflux.models.flux2.model.flux2_vae import vae as flux2_vae
    from mflux.models.flux2.variants.txt2img import flux2_klein

    import mlx_taef.api

    calls: list[dict[str, Any]] = []

    def _limits(condition: str) -> int:
        calls.append({"wired_for": condition})
        return 12

    def _watchdog(path: Path, scenario: str, **kwargs: object) -> _FakeWatchdog:
        calls[-1].update(kwargs, abort_path=path)
        return _FakeWatchdog()

    monkeypatch.setattr(flux2_klein, "Flux2Klein", _refuse_build)
    monkeypatch.setattr(mlx_taef.api, "TAEF2", _FakeTAEF2)
    monkeypatch.setattr(flux2_vae, "Flux2VAE", small_vae[0])
    monkeypatch.setattr(ab, "_install_worker_limits", _limits)
    monkeypatch.setattr(rs, "_install_live_watchdog", _watchdog)
    monkeypatch.setattr(ab, "_environment", lambda: json.loads(json.dumps(_ENV)))
    # Other tests in this process may have imported torch; the worker's check is about its own.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    return calls


@pytest.fixture
def latent(tmp_path: Path) -> Path:
    path = tmp_path / "lat.safetensors"
    mx.save_safetensors(
        str(path),
        {
            "latent": mx.random.normal((1, 6, 128), key=mx.random.key(3)),
            "height": mx.array(32),
            "width": mx.array(48),
        },
    )
    return path


@pytest.fixture(autouse=True)
def ready(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, small_vae: tuple[type, Path]) -> Path:
    """A machine whose VAE file and converted TAEF2 decoder are both in the local caches."""
    import mlx_taef.download

    monkeypatch.setattr(bench, "_pinned_vae_snapshot", lambda repo: small_vae[1])
    monkeypatch.setattr(mlx_taef.download, "CACHE_ROOT", tmp_path / "taef-cache")
    key = KERNELS["taef2"].source.cache_key(role="decoder")
    converted = tmp_path / "taef-cache" / "converted" / f"{key}.mlx.safetensors"
    converted.parent.mkdir(parents=True)
    converted.write_bytes(b"weights")
    return converted


def _worker(arm: str, latent: Path, out: Path) -> tuple[int, dict[str, Any]]:
    argv = ["--worker", arm, "--rep", "2", "--reps", "3", "--latent", str(latent)]
    code = fp.main([*argv, "--out-dir", str(out)])
    return code, json.loads((out / f"{arm}.rep2.json").read_text())


_DECODERS: dict[str, dict[str, Any]] = {
    "taef2": {
        "weight_dtypes": ["float32"],
        "weight_bytes": 5 * _MIB,
        "weight_files_sha256": {"taef2.safetensors": "5e5e"},
    },
    "full-vae": {
        "weight_dtypes": ["bfloat16"],
        "weight_bytes": 95 * _MIB,
        "weight_files_sha256": {"vae.safetensors": "f0f0"},
        "decode_mode": "low_memory",
        "encoder_left_out": True,
    },
}


def _record(arm: str, rep: int, footprint_gib: float, /, **changes: Any) -> dict[str, Any]:
    record = {
        "status": "ok",
        "arm": arm,
        "rep": rep,
        "reps": 3,
        "latent": "lat.safetensors",
        "latent_sha256": "1234",
        "settings": fp._settings(),
        "footprint_bytes": int(footprint_gib * _GIB),
        "baseline_footprint_bytes": _GIB // 4,
        "mlx_peak_bytes": _GIB // 8,
        "wall_s": 1.5,
        "height": 768,
        "width": 1024,
        "decoder": json.loads(json.dumps(_DECODERS[arm])),
        "imported_after_baseline": [],
        "installed_cap_gb": 12,
        "watchdog": dict(_FakeWatchdog.policy),
        "environment": json.loads(json.dumps(_ENV)),
    }
    environment = changes.pop("environment", {})
    record.update(changes)
    record["environment"].update(environment)
    return record


def _write(out: Path, record: dict[str, Any], name: str | None = None) -> None:
    out.mkdir(exist_ok=True)
    name = name or f"{record['arm']}.rep{record['rep']}"
    (out / f"{name}.json").write_text(json.dumps(record))


def _wait_gone(pid: int) -> bool:
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


# The footprint reader


def test_the_reader_returns_the_lifetime_peak_not_the_current_footprint(tmp_path: Path) -> None:
    """Bug: reading the current footprint, or another field of the structure, instead of the peak.

    The process touches 256 MiB, gives it back, then reads: only the lifetime peak still has it.
    """
    script = tmp_path / "touch.py"
    script.write_text(
        "import json, mmap, sys\n"
        f"sys.path.insert(0, {str(_ROOT)!r})\n"
        "from scripts.bench_decoder_footprint import _lifetime_peak_footprint as read\n"
        "before = read()\n"
        "block = mmap.mmap(-1, 256 * 1024**2)\n"
        "for page in range(0, len(block), 4096):\n"
        "    block[page] = 1\n"
        "block.close()\n"
        "print(json.dumps([before, read()]))\n"
    )
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    before, after = json.loads(out.stdout)
    assert 0 < before < 2 * _GIB
    # The start-up peak may sit a little above the footprint the block is added to.
    assert 200 * 1024**2 < after - before < 300 * 1024**2


class _Libc:
    def __init__(self, code: int) -> None:
        self.proc_pid_rusage = lambda pid, flavor, info: code


@pytest.mark.parametrize(
    ("libc", "reason"),
    [(object(), "proc_pid_rusage"), (_Libc(-1), "proc_pid_rusage"), (_Libc(0), "0 bytes")],
    ids=["no-such-call", "call-fails", "reports-zero"],
)
def test_the_reader_refuses_instead_of_returning_nothing(libc: object, reason: str) -> None:
    """Bug: a reader that returns None or 0 when macOS reports no footprint."""
    with pytest.raises(TaefError, match=reason):
        fp._lifetime_peak_footprint(libc=libc)


# The worker


def test_both_arms_import_everything_before_the_baseline_and_never_torch(tmp_path: Path) -> None:
    """Bug: a module only one arm imports is missing from the shared list, so it counts as model."""
    script = tmp_path / "imports.py"
    script.write_text(
        "import ast, inspect, json, sys, textwrap\n"
        f"sys.path.insert(0, {str(_ROOT)!r})\n"
        "import scripts.bench_decoder_footprint as fp\n"
        "fp._import_shared_modules()\n"
        # Python 3.14 loads a module of its own at the first `ast.unparse`, which only this
        # test calls.
        "ast.unparse(ast.parse('import os'))\n"
        "before = set(sys.modules)\n"
        "import scripts.bench_decode as bench\n"
        "from mlx_taef.api import TAEF2\n"
        "ran = 0\n"
        "for fn in (bench._prep_taef2, TAEF2.from_pretrained, bench._load_flux2_vae_only,\n"
        "           bench._pinned_vae_snapshot, fp._build, fp._weight_bytes):\n"
        "    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):\n"
        "        if isinstance(node, (ast.Import, ast.ImportFrom)):\n"
        "            exec(ast.unparse(node), {})\n"
        "            ran += 1\n"
        "new = sorted(set(sys.modules) - before)\n"
        "print(json.dumps([ran, new, 'torch' in sys.modules]))\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, env=env
    )
    ran, new, torch_loaded = json.loads(out.stdout.splitlines()[-1])
    assert ran >= 10  # the imports were found, so an empty `new` means something
    assert new == []
    assert torch_loaded is False


def test_a_record_holds_the_measurement_and_its_evidence(
    monkeypatch, latent: Path, tmp_path: Path
) -> None:
    """Bug: a reading stored under the wrong name, or a record without versions, latent or limits."""
    readings = iter([100, 900])
    monkeypatch.setattr(fp, "_lifetime_peak_footprint", lambda: next(readings))
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 55)

    code, record = _worker("taef2", latent, tmp_path / "out")

    assert code == 0
    assert record["status"] == "ok"
    assert (record["arm"], record["rep"], record["reps"]) == ("taef2", 2, 3)
    assert record["baseline_footprint_bytes"] == 100
    assert record["footprint_bytes"] == 900
    assert record["mlx_peak_bytes"] == 55
    assert record["watchdog_observed"]["peak_total_memory_bytes"] == 77
    assert record["watchdog_observed"]["peak_cache_memory_bytes"] == 33
    assert record["wall_s"] >= 0
    assert record["latent"] == "lat.safetensors"
    assert record["latent_sha256"] == ab._sha256(latent)
    assert record["environment"] == _ENV
    assert record["installed_cap_gb"] == 12
    # The dtype of the decoder that ran, read from its weights.
    assert record["decoder"]["weight_dtypes"] == ["float16"]


def test_the_full_vae_arm_decodes_with_the_unquantized_vae_file(
    latent: Path, tmp_path: Path
) -> None:
    """Bug: `quantize` left at its default 4, which builds the whole model instead of the VAE."""
    code, record = _worker("full-vae", latent, tmp_path / "out")
    assert code == 0
    assert record["decoder"]["source"] == "vae-only"
    assert record["decoder"]["quantize"] is None
    assert record["decoder"]["weight_dtypes"] == ["bfloat16"]
    assert record["decoder"]["revision"] == "e7b7"


def test_the_full_vae_arm_never_evaluates_the_encoder(
    monkeypatch, latent: Path, tmp_path: Path, small_vae: tuple[type, Path]
) -> None:
    """Bug: the encoder or `quant_conv` evaluated or kept in the arm that only decodes.

    Each is 16 MiB here, and the rest of this VAE with its decode stays far below 8 MiB.
    """
    in_use: list[int] = []

    def _read() -> int:
        if not in_use:
            mx.reset_peak_memory()
            in_use.append(mx.get_active_memory())
        return 1

    monkeypatch.setattr(fp, "_lifetime_peak_footprint", _read)
    code, record = _worker("full-vae", latent, tmp_path / "out")

    assert code == 0, record
    assert record["mlx_peak_bytes"] - in_use[0] < 8 * _MIB
    assert record["decoder"]["encoder_left_out"] is True
    saved = mx.load(str(small_vae[1] / "vae" / "small.safetensors"))
    unused = ("encoder.", "quant_conv.")
    used = [array.nbytes for name, array in saved.items() if not name.startswith(unused)]
    assert 0 < len(used) < len(saved)
    assert record["decoder"]["weight_bytes"] == sum(used)


def test_the_full_vae_image_is_the_same_without_its_encoder(latent: Path, tmp_path: Path) -> None:
    """Bug: a part the decode needs left out too, such as `post_quant_conv` or `bn`."""
    code, record = _worker("full-vae", latent, tmp_path / "out")
    assert code == 0, record
    image = np.asarray(Image.open(tmp_path / "out" / record["image"]))
    whole = bench._prep_full_vae_flux2(mx.load(str(latent))["latent"], 32, 48, quantize=None)
    assert image.std() > 1  # an image with content, not one flat colour
    assert np.array_equal(image, np.asarray(whole())[0])


@pytest.mark.parametrize("arm", ["taef2", "full-vae"])
def test_a_weight_file_is_hashed_only_after_the_reading(
    monkeypatch, latent: Path, tmp_path: Path, small_vae: tuple[type, Path], arm: str
) -> None:
    """Bug: a hash inside the measured part of one arm, or a record that names no weight file."""
    from mlx_taef.download import get_or_convert

    events: list[str] = []
    real = values.sha256_file

    def _hash(path: Path) -> str:
        events.append(f"hash {path.name}")
        return real(path)

    def _read() -> int:
        events.append("read")
        return 1

    monkeypatch.setattr(values, "sha256_file", _hash)
    monkeypatch.setattr(fp, "_lifetime_peak_footprint", _read)
    record = _worker(arm, latent, tmp_path / "out")[1]

    # The file each arm's own loader opens.
    used = {
        "taef2": get_or_convert(KERNELS["taef2"], role="decoder"),
        "full-vae": small_vae[1] / "vae" / "small.safetensors",
    }[arm]
    assert events == ["read", "read", f"hash {used.name}"]
    digest = hashlib.sha256(used.read_bytes()).hexdigest()
    assert record["decoder"]["weight_files_sha256"] == {used.name: digest}


def test_the_record_names_the_latent_that_was_decoded(
    monkeypatch, latent: Path, tmp_path: Path
) -> None:
    """Bug: hashing the latent after the decode, so a file replaced meanwhile is named instead."""
    decoded = ab._sha256(latent)
    real = bench._prep_taef2

    def _prep(*args: Any) -> Any:
        decode = real(*args)
        latent.write_bytes(b"another latent")
        return decode

    monkeypatch.setattr(bench, "_prep_taef2", _prep)
    assert _worker("taef2", latent, tmp_path / "out")[1]["latent_sha256"] == decoded


def test_both_arms_run_under_the_same_limits(
    limits: list[dict[str, Any]], latent: Path, tmp_path: Path
) -> None:
    """Bug: one arm with its own cache limit, wired cap or wall budget."""
    for arm in ("taef2", "full-vae"):
        assert _worker(arm, latent, tmp_path / "out")[0] == 0
    taef2, full = limits
    assert taef2.pop("abort_path") == tmp_path / "out" / "taef2.rep2.abort.json"
    assert full.pop("abort_path") == tmp_path / "out" / "full-vae.rep2.abort.json"
    assert taef2 == full
    # The full VAE is the larger arm, so its cap and cache bound serve both.
    assert taef2["wired_for"] == "vanilla_vae"
    assert taef2["cache_limit_bytes"] == 6 * _GIB


def test_the_peak_is_read_after_the_decode_and_before_the_image_is_saved(
    monkeypatch, latent: Path, tmp_path: Path
) -> None:
    """Bug: reading before `mx.eval` (nothing decoded yet) or after the PNG encoder ran."""
    events: list[str] = []
    real_eval = mx.eval

    def _eval(*args: object) -> None:
        events.append("eval")
        real_eval(*args)

    def _read() -> int:
        events.append("read")
        return 1

    monkeypatch.setattr(mx, "eval", _eval)
    monkeypatch.setattr(fp, "_lifetime_peak_footprint", _read)
    monkeypatch.setattr(
        ab, "_save_png", lambda image, path: (events.append("png"), path.write_bytes(b"x"))
    )
    assert _worker("taef2", latent, tmp_path / "out")[0] == 0
    # The first eval is the latent unpack in `_prep_taef2`, the second the decoded image.
    assert events == ["read", "eval", "eval", "read", "png"]


def test_an_unreadable_footprint_fails_the_unit_with_the_reason(
    monkeypatch, latent: Path, tmp_path: Path
) -> None:
    """Bug: an `ok` record with a missing footprint."""

    def _unreadable() -> int:
        raise TaefError("macOS reports no footprint")

    monkeypatch.setattr(fp, "_lifetime_peak_footprint", _unreadable)
    code, record = _worker("taef2", latent, tmp_path / "out")
    assert code == 1
    assert record["status"] == "failed"
    assert "macOS reports no footprint" in record["error"]
    assert record["environment"]["git_commit"] == "aaaa1111"
    assert "footprint_bytes" not in record


def test_a_worker_that_loaded_torch_fails(monkeypatch, latent: Path, tmp_path: Path) -> None:
    """Bug: torch's memory counted as the decoder's."""
    monkeypatch.setitem(sys.modules, "torch", object())
    code, record = _worker("taef2", latent, tmp_path / "out")
    assert (code, record["status"]) == (1, "failed")
    assert "torch" in record["error"]


def test_a_module_loaded_after_the_baseline_is_named_in_the_record(
    monkeypatch, latent: Path, tmp_path: Path
) -> None:
    """Bug: an import that lands in one arm's peak and leaves no trace in its record."""
    real = bench._prep_taef2

    def _prep(*args: Any) -> Any:
        monkeypatch.setitem(sys.modules, "late_module", object())
        return real(*args)

    monkeypatch.setattr(bench, "_prep_taef2", _prep)
    record = _worker("taef2", latent, tmp_path / "out")[1]
    assert record["imported_after_baseline"] == ["late_module"]


def test_an_interrupted_write_leaves_no_half_record(monkeypatch, tmp_path: Path) -> None:
    """Bug: writing the record in place, so a kill mid-write leaves a broken file under its name."""
    target = tmp_path / "taef2.rep1.json"
    real = Path.write_text

    def _torn(self: Path, text: str, *args: Any, **kwargs: Any) -> int:
        real(self, text[: len(text) // 2])
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", _torn)
    with pytest.raises(KeyboardInterrupt):
        fp._write_record(target, {"status": "ok"})
    assert not target.exists()


# One unit's process


def test_a_unit_runs_in_the_callers_process_group(tmp_path: Path) -> None:
    """Bug: a group or session of its own, where a supervisor of the script's group misses it."""
    seen = tmp_path / "group"
    unit = tmp_path / "unit.py"
    unit.write_text(f"import os\nopen({str(seen)!r}, 'w').write(str(os.getpgrp()))\n")
    assert fp._run_unit([sys.executable, str(unit)], 30.0) == 0
    assert int(seen.read_text()) == os.getpgrp()


def test_a_unit_over_its_time_is_killed(tmp_path: Path) -> None:
    """Bug: a timeout that leaves the unit running, waits for its end, or only asks it to stop."""
    pid_file = tmp_path / "pid"
    command = ["/bin/sh", "-c", f"trap '' TERM; echo $$ > '{pid_file}'; exec sleep 20"]
    started = time.monotonic()
    assert fp._run_unit(command, 1.0) is None
    elapsed = time.monotonic() - started
    unit = int(pid_file.read_text())
    gone = _wait_gone(unit)
    if not gone:
        os.kill(unit, signal.SIGKILL)
    assert gone
    assert elapsed < 10  # killed, not waited for until its own end


def test_a_terminated_run_takes_its_unit_down(tmp_path: Path) -> None:
    """Bug: a SIGTERM sent to the script alone ends it and leaves the worker decoding."""
    pid_file = tmp_path / "pid"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(_ROOT)!r})\n"
        "import scripts.bench_decoder_footprint as fp\n"
        f"fp._run_unit(['/bin/sh', '-c', \"echo $$ > '{pid_file}'; exec sleep 60\"], 50.0)\n"
    )
    proc = subprocess.Popen([sys.executable, str(driver)])
    try:
        for _ in range(1200):  # a slow machine needs time to import
            if pid_file.exists() and pid_file.read_text().strip():
                break
            time.sleep(0.05)
        worker = int(pid_file.read_text())
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 143
        gone = _wait_gone(worker)
        if not gone:
            os.kill(worker, signal.SIGKILL)
        assert gone
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize("moment", ["spawn", "cleanup"])
def test_a_sigterm_beside_the_wait_still_takes_the_unit_down(tmp_path: Path, moment: str) -> None:
    """Bug: a signal that lands before the script knows its unit, or while it cleans up after one."""
    pid_file = tmp_path / "pid"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import os, signal, subprocess, sys\n"
        f"sys.path.insert(0, {str(_ROOT)!r})\n"
        "import scripts.bench_decoder_footprint as fp\n"
        "sent = []\n"
        "def terminate(now):\n"
        f"    if now == {moment!r} and not sent:\n"
        "        sent.append(now)\n"
        "        os.kill(os.getpid(), signal.SIGTERM)\n"
        "class Popen(subprocess.Popen):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__(*args, **kwargs)\n"
        f"        open({str(pid_file)!r}, 'w').write(str(self.pid))\n"
        "        terminate('spawn')\n"
        "    def kill(self):\n"
        "        terminate('cleanup')\n"
        "        super().kill()\n"
        "fp.subprocess.Popen = Popen\n"
        "fp._run_unit(['/bin/sleep', '60'], 0.5)\n"
    )
    done = subprocess.run([sys.executable, str(driver)], stderr=subprocess.DEVNULL, timeout=30)
    unit = int(pid_file.read_text())
    gone = _wait_gone(unit)
    if not gone:
        os.kill(unit, signal.SIGKILL)
    assert gone
    assert done.returncode == 143


# The run


class _Units:
    """Stands in for the unit processes: writes the record a worker would, or fails like one."""

    def __init__(
        self,
        fail_at: str | None = None,
        how: str = "exit",
        changes: dict[str, Any] | None = None,
    ) -> None:
        self.ran: list[str] = []
        self.timeouts: list[float] = []
        self.fail_at, self.how, self.changes = fail_at, how, changes or {}

    def __call__(self, command: list[str], timeout_s: float) -> int | None:
        args = fp._build_argparser().parse_args(command[2:])
        assert Path(command[1]).name == "bench_decoder_footprint.py"
        name = f"{args.worker}.rep{args.rep}"
        self.ran.append(name)
        self.timeouts.append(timeout_s)
        if name == self.fail_at:
            if self.how == "timeout":
                return None
            if self.how == "abort":
                payload = {"status": "aborted", "reason": "memory_ceiling", "ceiling_bytes": 9}
                (args.out_dir / f"{name}.abort.json").write_text(json.dumps(payload))
                return 70
            return 3
        gib = 0.5 if args.worker == "taef2" else 2.0
        sha = ab._sha256(args.latent)
        record = _record(args.worker, args.rep, gib, **{"latent_sha256": sha, **self.changes})
        _write(args.out_dir, record, name)
        return 0


def _run(latent: Path, out: Path, *extra: str) -> int:
    return fp.main(["--out-dir", str(out), "--latent", str(latent), *extra])


def test_the_order_swaps_every_rep_and_a_second_run_repeats_none(
    monkeypatch, ready: Path, latent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bug: one arm always first (what follows a decode lands on the other), or units repeated."""
    units = _Units()
    monkeypatch.setattr(fp, "_run_unit", units)
    assert _run(latent, tmp_path / "out", "--reps", "2") == 0
    assert units.ran == ["taef2.rep1", "full-vae.rep1", "full-vae.rep2", "taef2.rep2"]
    assert "ratio 4.00" in capsys.readouterr().out

    assert _run(latent, tmp_path / "out", "--reps", "2") == 0
    assert len(units.ran) == 4


def test_the_default_is_six_reps_per_arm(monkeypatch, ready, latent, tmp_path) -> None:
    """Bug: a changed default, which changes what the documented command measures."""
    units = _Units()
    monkeypatch.setattr(fp, "_run_unit", units)
    assert _run(latent, tmp_path / "out") == 0
    assert len(units.ran) == 12


def test_the_parent_waits_longer_than_the_workers_own_budget(
    monkeypatch, limits, ready, latent, tmp_path
) -> None:
    """Bug: a parent timeout that fires first, so the watchdog never writes why it stopped."""
    assert _worker("taef2", latent, tmp_path / "w")[0] == 0
    units = _Units()
    monkeypatch.setattr(fp, "_run_unit", units)
    assert _run(latent, tmp_path / "out", "--reps", "1") == 0
    assert min(units.timeouts) > limits[0]["wall_budget_s"] > 0


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"status": "failed"}, "failed"),
        ({"environment": {"git_commit": "bbbb"}}, "git_commit bbbb -> aaaa1111"),
        ({"environment": {"git_dirty": True, "git_dirty_digest": "d1"}}, "source uncommitted d1"),
        ({"environment": {"git_dirty": None}}, "source"),
        ({"environment": {"mlx": "0.31.0"}}, "mlx 0.31.0 -> 0.32.5"),
        ({"environment": {"mflux": "0.24.0"}}, "mflux 0.24.0 -> 0.25.0"),
        ({"environment": {"mlx-taef": "0.9.0"}}, "mlx-taef 0.9.0 -> 0.10.1"),
        ({"latent_sha256": "other"}, "latent_sha256 other"),
        ({"settings": {"cache_limit_bytes": 1}}, "settings"),
        ({"arm": "full-vae"}, "full-vae rep 1"),
        ({"rep": 2}, "taef2 rep 2"),
    ],
)
def test_a_record_made_differently_is_measured_again_and_says_why(
    monkeypatch, ready, latent, tmp_path, capsys, changes: dict[str, Any], reason: str
) -> None:
    """Bug: a dropped comparison, which mixes this run with a record of other code or inputs."""
    out = tmp_path / "out"
    sha = ab._sha256(latent)
    _write(out, _record("taef2", 1, 0.5, **{"latent_sha256": sha, **changes}), "taef2.rep1")
    _write(out, _record("full-vae", 1, 2.0, latent_sha256=sha))
    units = _Units()
    monkeypatch.setattr(fp, "_run_unit", units)
    assert _run(latent, out, "--reps", "1") == 0
    assert units.ran == ["taef2.rep1"]
    (line,) = [x for x in capsys.readouterr().out.splitlines() if x.startswith("[run] taef2 rep 1")]
    assert reason in line


@pytest.mark.parametrize(
    ("how", "status", "reason"),
    [
        ("exit", "failed", "exit code 3"),
        ("abort", "aborted", "memory_ceiling"),
        ("timeout", "failed", "killed"),
    ],
)
def test_the_run_stops_at_the_first_unit_that_did_not_finish(
    monkeypatch, ready, latent, tmp_path, how: str, status: str, reason: str
) -> None:
    """Bug: loading the next model after a unit failed, or losing why it failed."""
    units = _Units(fail_at="full-vae.rep1", how=how)
    monkeypatch.setattr(fp, "_run_unit", units)
    out = tmp_path / "out"
    assert _run(latent, out) == 1
    assert units.ran == ["taef2.rep1", "full-vae.rep1"]
    record = json.loads((out / "full-vae.rep1.json").read_text())
    assert record["status"] == status
    assert reason in record["error"]
    assert record["environment"] == _ENV
    assert json.loads((out / "taef2.rep1.json").read_text())["status"] == "ok"


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"latent_sha256": "other"}, "latent_sha256 other"),
        ({"environment": {"git_commit": "bbbb"}}, "git_commit bbbb"),
        ({"settings": {"cache_limit_bytes": 1}}, "settings"),
        ({"arm": "full-vae"}, "full-vae rep 1"),
        ({"rep": 2}, "taef2 rep 2"),
    ],
)
def test_the_run_rejects_a_unit_that_measured_something_else(
    monkeypatch, latent, tmp_path, changes: dict[str, Any], named: str
) -> None:
    """Bug: any `ok` record accepted from a unit, whatever latent, code or settings it names."""
    units = _Units(changes=changes)
    monkeypatch.setattr(fp, "_run_unit", units)
    assert _run(latent, tmp_path / "out") == 1
    assert units.ran == ["taef2.rep1"]
    record = json.loads((tmp_path / "out" / "taef2.rep1.json").read_text())
    assert record["status"] == "failed"
    assert named in record["error"]


def test_an_old_abort_file_does_not_explain_a_new_failure(
    monkeypatch, ready, latent, tmp_path
) -> None:
    """Bug: a leftover abort file read as this unit's, so a crash is reported as a memory stop."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "taef2.rep1.abort.json").write_text(json.dumps({"reason": "memory_ceiling"}))
    monkeypatch.setattr(fp, "_run_unit", _Units(fail_at="taef2.rep1"))
    assert _run(latent, out) == 1
    assert "exit code 3" in json.loads((out / "taef2.rep1.json").read_text())["error"]


def test_an_earlier_record_is_kept_under_another_name_and_no_longer_read(
    monkeypatch, ready, latent, tmp_path, capsys
) -> None:
    """Bug: the old record, abort file or image deleted, overwritten, or read as a current one.

    Both re-measurements happen in the same second, so the second must not replace the first's.
    """
    monkeypatch.setattr(ab, "_utc_now", lambda: datetime(2026, 12, 26, 10, 11, 12, tzinfo=UTC))
    units = _Units()
    monkeypatch.setattr(fp, "_run_unit", units)
    out = tmp_path / "out"
    sha = ab._sha256(latent)
    _write(out, _record("full-vae", 1, 2.0, latent_sha256=sha))
    kept: dict[str, bytes] = {}
    for commit, stamp in (("bbbb", "20261226T101112Z"), ("cccc", "20261226T101112Z-2")):
        old = _record("taef2", 1, 9.0, latent_sha256=sha, environment={"git_commit": commit})
        _write(out, old)
        if commit == "cccc":  # the first time there is no abort file
            (out / "taef2.rep1.abort.json").write_text("abort cccc")
            kept[f"taef2.rep1.{stamp}.abort.json"] = b"abort cccc"
        (out / "taef2.rep1.png").write_text(f"image {commit}")
        kept[f"taef2.rep1.{stamp}.json"] = json.dumps(old).encode()
        kept[f"taef2.rep1.{stamp}.png"] = f"image {commit}".encode()
        assert _run(latent, out, "--reps", "1") == 0
    # The stand-in unit writes a record only, so nothing else is left under the current names.
    names = {"taef2.rep1.json", "full-vae.rep1.json"}
    assert {p.name: p.read_bytes() for p in out.iterdir() if p.name not in names} == kept

    capsys.readouterr()
    assert _run(latent, out, "--reps", "1") == 0
    assert units.ran == ["taef2.rep1", "taef2.rep1"]
    printed = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "taef2 1 0.500 0.500 0.500 0.250" in printed


def test_a_dry_run_leaves_a_stale_record_in_place(monkeypatch, ready, latent, tmp_path) -> None:
    """Bug: a dry run that renames the record it only reports on."""
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    out = tmp_path / "out"
    _write(out, _record("taef2", 1, 0.5, status="failed"))
    assert _run(latent, out, "--dry-run") == 0
    assert [p.name for p in out.iterdir()] == ["taef2.rep1.json"]


def test_reps_above_the_asked_number_are_set_aside_before_the_summary(
    monkeypatch, latent, tmp_path, capsys
) -> None:
    """Bug: leftovers of a longer run in the table, or a summary they make fail, or a silent move."""
    monkeypatch.setattr(ab, "_utc_now", lambda: datetime(2026, 12, 26, 10, 11, 12, tzinfo=UTC))
    monkeypatch.setattr(fp, "_run_unit", _Units())
    out = tmp_path / "out"
    sha = ab._sha256(latent)
    _write(out, _record("taef2", 3, 9.0, latent_sha256=sha, environment={"git_commit": "bbbb"}))
    _write(out, _record("full-vae", 12, 9.0, latent_sha256=sha))
    (out / "full-vae.rep12.png").write_text("image")

    assert _run(latent, out, "--reps", "2", "--dry-run") == 0
    assert len(list(out.iterdir())) == 3

    capsys.readouterr()
    assert _run(latent, out, "--reps", "2") == 0
    current = {f"{arm}.rep{rep}.json" for arm in ("taef2", "full-vae") for rep in (1, 2)}
    assert {p.name for p in out.iterdir()} - current == {
        "taef2.rep3.20261226T101112Z.json",
        "full-vae.rep12.20261226T101112Z.json",
        "full-vae.rep12.20261226T101112Z.png",
    }
    printed = capsys.readouterr().out
    assert "taef2 rep 3" in printed
    assert "full-vae rep 12" in printed
    assert "ratio 4.00" in printed


# Checks before the first unit


def _no_unit(command: list[str], timeout_s: float) -> int:
    raise AssertionError(f"a unit was started: {command}")


def test_dry_run_lists_the_units_and_starts_none(
    monkeypatch, ready, latent, tmp_path, capsys
) -> None:
    """Bug: a dry run that launches a unit, creates the output folder or hides a setting."""
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    out = tmp_path / "out"
    assert _run(latent, out, "--dry-run", "--reps", "2") == 0
    printed = capsys.readouterr().out
    for expected in ("taef2 rep 1", "full-vae rep 2", "cache_limit_bytes", str(tmp_path)):
        assert expected in printed
    assert not out.exists()


@pytest.mark.parametrize("extra", [["--dry-run"], []], ids=["dry-run", "run"])
def test_a_missing_vae_snapshot_stops_the_run_and_is_named(
    monkeypatch, ready, latent, tmp_path, capsys, extra: list[str]
) -> None:
    """Bug: TAEF2 units measured for a comparison whose other arm cannot run."""

    def _missing(repo: str) -> Path:
        raise TaefError(f"the VAE of {repo!r} is not complete")

    monkeypatch.setattr(bench, "_pinned_vae_snapshot", _missing)
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert _run(latent, tmp_path / "out", *extra) == 1
    assert "'black-forest-labs/FLUX.2-klein-4B' is not complete" in capsys.readouterr().out


def test_an_unconverted_taef2_decoder_stops_the_run(
    monkeypatch, ready: Path, latent, tmp_path, capsys
) -> None:
    """Bug: the first TAEF2 unit converting its weights, whose memory lands in the peak."""
    ready.rename(ready.with_suffix(".away"))
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert _run(latent, tmp_path / "out") == 1
    assert "mlx-taef bench --variant taef2" in capsys.readouterr().out


def test_an_unknown_source_state_stops_the_run(
    monkeypatch, ready, latent, tmp_path, capsys
) -> None:
    """Bug: measuring records that cannot say which code made them."""
    monkeypatch.setattr(ab, "_environment", lambda: {**_ENV, "git_commit": None})
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert _run(latent, tmp_path / "out") == 1
    assert "git" in capsys.readouterr().out


def test_a_latent_that_differs_from_its_sidecar_stops_the_run(
    monkeypatch, ready, latent, tmp_path, capsys
) -> None:
    """Bug: a changed test latent decoded as if it were the published one."""
    latent.with_name("lat.safetensors.sha256").write_text("00ff  lat.safetensors\n")
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert _run(latent, tmp_path / "out") == 1
    assert "sha256" in capsys.readouterr().out


def test_a_latent_of_another_family_stops_the_run(monkeypatch, ready, tmp_path, capsys) -> None:
    """Bug: another model's latent decoded by the FLUX.2 decoders."""
    other = tmp_path / "other.safetensors"
    mx.save_safetensors(
        str(other), {"latent": mx.zeros((1, 6, 128))}, metadata={"family": "flux3-image-klein"}
    )
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert _run(other, tmp_path / "out") == 1
    assert "flux3-image-klein" in capsys.readouterr().out


def test_the_default_latent_is_the_committed_fixture_and_matches_its_sidecar(
    monkeypatch, ready, tmp_path, capsys
) -> None:
    """Bug: a default path that does not exist, or that skips the sidecar check."""
    monkeypatch.setattr(fp, "_run_unit", _no_unit)
    assert fp.main(["--out-dir", str(tmp_path / "out"), "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "flux2_klein_base_4b.safetensors" in printed
    assert "936ea693fdd0744afc929193b9748b1aebb609287da1a1fbdb47b7c737d2908a" in printed


@pytest.mark.parametrize(
    "argv",
    [["--out-dir", "x", "--reps", "0"], [], ["--out-dir", "x", "--worker", "taef2"]],
    ids=["no-reps", "no-out-dir", "worker-without-rep"],
)
def test_a_command_line_that_measures_nothing_is_refused(argv: list[str]) -> None:
    """Bug: `--reps 0` or a missing folder accepted, then an empty run that exits 0."""
    with pytest.raises(SystemExit) as stop:
        fp.main(argv)
    assert stop.value.code == 2


# The summary


def _three_reps(out: Path) -> None:
    for rep, (small, large) in enumerate([(0.5, 2.0), (0.75, 4.0), (1.5, 2.5)], start=1):
        _write(out, _record("taef2", rep, small))
        _write(out, _record("full-vae", rep, large))


def test_the_summary_gives_each_arm_the_difference_and_the_ratio(tmp_path: Path, capsys) -> None:
    """Bug: a mean for a median, swapped arms, or GB printed as GiB."""
    _three_reps(tmp_path)
    (tmp_path / "taef2.rep9.abort.json").write_text("{}")  # not a record
    assert fp.main(["--summarize", str(tmp_path)]) == 0
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "taef2 3 0.750 0.500 1.500 0.250" in lines
    assert "full-vae 3 2.500 2.000 4.000 0.250" in lines
    assert any("difference 1.750 GiB" in line and "ratio 3.33" in line for line in lines)


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"environment": {"git_commit": "bbbb"}}, "git_commit"),
        ({"environment": {"git_dirty": True, "git_dirty_digest": "d1"}}, "source"),
        ({"environment": {"mlx": "0.31.0"}}, "mlx"),
        ({"latent_sha256": "other"}, "latent_sha256"),
        ({"settings": {}}, "settings"),
        ({"status": "failed"}, "failed"),
        ({"footprint_bytes": None}, "footprint"),
        ({"height": None}, "height"),
        ({"watchdog": None}, "watchdog"),
        ({"installed_cap_gb": 10}, "installed_cap_gb"),
        ({"watchdog": {"ceiling_bytes": 1}}, "watchdog"),
        ({"decoder": {**_DECODERS["full-vae"], "weight_dtypes": ["float32"]}}, "weight_dtypes"),
        (
            {"decoder": {**_DECODERS["full-vae"], "weight_files_sha256": {"vae.safetensors": "0"}}},
            "weight_files_sha256",
        ),
    ],
)
def test_the_summary_refuses_records_that_do_not_belong_together(
    tmp_path: Path, capsys, changes: dict[str, Any], named: str
) -> None:
    """Bug: one table over records of different code, versions, latents or failed units."""
    _three_reps(tmp_path)
    _write(tmp_path, _record("full-vae", 2, 4.0, **changes))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    printed = capsys.readouterr()
    assert named in printed.err
    assert "ratio" not in printed.out


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"installed_cap_gb": 10}, "installed_cap_gb"),
        ({"watchdog": {"ceiling_bytes": 1}}, "watchdog"),
    ],
)
def test_the_summary_refuses_arms_that_ran_under_different_limits(
    tmp_path: Path, capsys, changes: dict[str, Any], named: str
) -> None:
    """Bug: limits compared within each arm only, so one arm may run under tighter ones."""
    _write(tmp_path, _record("taef2", 1, 0.5))
    _write(tmp_path, _record("full-vae", 1, 2.0, **changes))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    assert named in capsys.readouterr().err


def test_the_summary_refuses_records_that_name_no_weight_file(tmp_path: Path, capsys) -> None:
    """Bug: decoders that agree only because no record says which weights it held."""
    for arm in ("taef2", "full-vae"):
        _write(tmp_path, _record(arm, 1, 1.0, decoder={"weight_dtypes": ["float32"]}))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    assert "weight_files_sha256" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("small", "large", "missing"),
    [
        ((1, 2, 3), (1, 2), ["full-vae rep 3"]),
        ((1,), (1, 2), ["taef2 rep 2"]),
        ((1, 3), (1, 3), ["taef2 rep 2", "full-vae rep 2"]),
        ((2,), (2,), ["taef2 rep 1", "full-vae rep 1"]),
    ],
    ids=["full-vae-short", "taef2-short", "gap-in-both", "not-from-one"],
)
def test_the_summary_needs_the_same_reps_in_both_arms(
    tmp_path: Path, capsys, small: tuple[int, ...], large: tuple[int, ...], missing: list[str]
) -> None:
    """Bug: medians over arms of different length, or over what an interrupted run left."""
    for arm, reps in (("taef2", small), ("full-vae", large)):
        for rep in reps:
            _write(tmp_path, _record(arm, rep, 1.0))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    printed = capsys.readouterr()
    assert "ratio" not in printed.out
    assert [part for part in missing if part not in printed.err] == []
    assert printed.err.count("no record for") == len(missing)


@pytest.mark.parametrize(
    ("changes", "inside"),
    [({"arm": "taef2"}, "taef2 rep 2"), ({"rep": 1}, "full-vae rep 1")],
    ids=["other-arm", "other-rep"],
)
def test_the_summary_refuses_a_record_under_another_units_name(
    tmp_path: Path, capsys, changes: dict[str, Any], inside: str
) -> None:
    """Bug: a copied file counted for the arm or rep it was measured as."""
    _three_reps(tmp_path)
    _write(tmp_path, _record("full-vae", 2, 4.0, **changes), "full-vae.rep2")
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    printed = capsys.readouterr().err
    assert "full-vae.rep2.json" in printed
    assert inside in printed


def test_the_summary_counts_reps_from_one(tmp_path: Path, capsys) -> None:
    """Bug: a rep 0, which no run makes, in the table beside a complete 1 to N."""
    _three_reps(tmp_path)
    for arm in ("taef2", "full-vae"):
        _write(tmp_path, _record(arm, 0, 9.0))
    assert fp.main(["--summarize", str(tmp_path)]) == 0
    assert "taef2 3 0.750" in " ".join(capsys.readouterr().out.split())


def test_the_table_says_what_was_measured_and_how(tmp_path: Path, capsys) -> None:
    """Bug: a figure without its scope, image size, dtypes, decode mode, limits or arithmetic."""
    _three_reps(tmp_path)
    assert fp.main(["--summarize", str(tmp_path)]) == 0
    printed = " ".join(capsys.readouterr().out.split())
    for expected in (
        "image 1024x768",
        "Lifetime peak physical footprint of the process, up to its first decoded image, GiB:",
        "taef2 weights: float32, 5.0 MiB",
        "full-vae weights: bfloat16, 95.0 MiB, decode mode low_memory, encoder left out",
        "wired cap 12 GiB, MLX cache limit 6 GiB, watchdog stops at 28 GiB or 270 s",
        "from the two medians; no baseline is subtracted",
    ):
        assert expected in printed
    # Said only when they apply.
    assert "equals the baseline" not in printed
    assert "imported after the baseline" not in printed


def test_the_table_flags_a_peak_the_decode_did_not_set_and_late_imports(
    tmp_path: Path, capsys
) -> None:
    """Bug: a start-up peak read as the decoder's, or a module only one arm loaded left unsaid."""
    _three_reps(tmp_path)
    _write(tmp_path, _record("taef2", 2, 0.25))  # the baseline of these records
    _write(tmp_path, _record("full-vae", 3, 2.5, imported_after_baseline=["late_module"]))
    assert fp.main(["--summarize", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    (flagged,) = [line for line in lines if "equals the baseline" in line]
    assert "taef2 rep 2" in flagged
    (late,) = [line for line in lines if "imported after the baseline" in line]
    assert "full-vae" in late
    assert "late_module" in late


def test_the_summary_refuses_records_that_cannot_name_their_code(tmp_path: Path, capsys) -> None:
    """Bug: records that agree only because none of them knows its commit."""
    for arm in ("taef2", "full-vae"):
        _write(tmp_path, _record(arm, 1, 1.0, environment={"git_commit": None}))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    assert "source" in capsys.readouterr().err


@pytest.mark.parametrize("arms", [(), ("taef2",)], ids=["empty", "one-arm"])
def test_the_summary_needs_both_arms(tmp_path: Path, capsys, arms: tuple[str, ...]) -> None:
    """Bug: a comparison printed, or a traceback, when one arm has no record."""
    for arm in arms:
        _write(tmp_path, _record(arm, 1, 1.0))
    assert fp.main(["--summarize", str(tmp_path)]) == 1
    assert "no record for full-vae" in capsys.readouterr().err
