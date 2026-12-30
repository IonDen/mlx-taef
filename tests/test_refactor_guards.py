"""Guard: the committed parity oracle must not be silently MODIFIED or DELETED.

Committed reference fixtures and converted weights are the bit-exact oracle. A diff against the
merge-base catches any modification/deletion of an existing oracle file, and a symlink put in its
place. New model fixtures may be ADDED (e.g. a new variant's reference latents + converted
weights) — only changes to files that already existed are rejected. `tests/fixtures.toml` is
covered separately by `test_fixtures_integrity` (every listed hash must match), so it is not
guarded here.

The guard does its work on pull requests. On a push to `main` the base is HEAD itself, so the diff
is empty and the test passes whatever the push changed. It needs the base ref: without one the
test fails on CI, where the checkout has to bring the full history, and skips elsewhere.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROTECTED = ("tests/reference/", "tests/converted/")


def _git(repo: Path, *argv: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *argv], cwd=repo, capture_output=True, text=True, check=check)


def _base_ref(repo: Path) -> str | None:
    """The ref the branch is compared with, or None when the checkout has neither."""
    for ref in ("origin/main", "main"):
        if _git(repo, "rev-parse", "--verify", "-q", ref, check=False).returncode == 0:
            return ref
    return None


def _required_base_ref(repo: Path) -> str:
    """`_base_ref`; without one the running test ends, failed on CI and skipped elsewhere."""
    base = _base_ref(repo)
    if base is None:
        missing = "no origin/main or main ref to diff the committed fixtures against"
        if os.environ.get("CI"):
            pytest.fail(f"{missing}; this job's checkout step needs `fetch-depth: 0`")
        pytest.skip(missing)
    return base


def _changed_oracle_files(repo: Path, base: str) -> list[str]:
    """The protected files that existed where HEAD left `base` and are changed or gone in HEAD."""
    merge_base = _git(repo, "merge-base", base, "HEAD").stdout.strip()
    # --diff-filter=MDT: only Modified/Deleted files and those whose Type changed (a symlink in the
    # file's place) — Added (new-model) fixtures are allowed.
    # --no-renames: a moved file is a deleted and an added one, not a rename the filter leaves out.
    # -z: names as they are, ended by NUL; without it git quotes a non-ASCII name.
    changed = _git(
        repo,
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-filter=MDT",
        f"{merge_base}...HEAD",
    ).stdout.split("\0")
    return [f for f in changed if any(f.startswith(p) for p in PROTECTED)]


def test_committed_fixtures_are_not_modified_or_deleted():
    touched = _changed_oracle_files(REPO, _required_base_ref(REPO))
    assert touched == [], (
        f"committed oracle fixtures must not be modified/deleted, changed: {touched}"
    )


_LATENT = "tests/reference/taef1/latent.safetensors"
_WEIGHTS = "tests/converted/taef1.safetensors"


@pytest.fixture
def pull_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A repository as a CI checkout of a pull request leaves it: `origin/main` holds one
    reference fixture, one converted weight and one source file, there is no local `main`, and
    HEAD is detached. Nothing of the user's git setup counts (its config, templates, a `GIT_DIR`
    set by a hook)."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "no-config"))
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.invalid")
    repo = tmp_path / "repo"
    for name in (_LATENT, _WEIGHTS, "src/a.py"):
        (repo / name).parent.mkdir(parents=True)
        (repo / name).write_text(f"the committed bytes of {name}\n")
    _git(repo, "init", "-q", "--template=", "--initial-branch=main")
    _commit(repo)
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(repo, "checkout", "-q", "--detach")
    _git(repo, "branch", "-q", "-D", "main")
    return repo


def _commit(repo: Path) -> None:
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "change")


def _changed_against_main(repo: Path) -> list[str]:
    """What the guard reports for the pull request, once its changes are committed."""
    _commit(repo)
    base = _base_ref(repo)
    assert base == "origin/main"  # a skip for a missing base would hide a broken lookup
    return _changed_oracle_files(repo, base)


@pytest.mark.parametrize("fixture", [_LATENT, _WEIGHTS])
def test_a_modified_fixture_is_reported(pull_request: Path, fixture: str) -> None:
    """The one-line bug this catches: `M` dropped from the diff filter, one of the two folders
    dropped from `PROTECTED`, or `origin/main`, the only base a CI checkout has, no longer
    tried."""
    (pull_request / fixture).write_text("other bytes\n")

    assert _changed_against_main(pull_request) == [fixture]


@pytest.mark.parametrize("name", ["latent_ø.safetensors", "latent new.safetensors"])
def test_a_modified_fixture_is_reported_whatever_its_name(pull_request: Path, name: str) -> None:
    """git quotes and escapes a non-ASCII path unless `-z` is given. The one-line bug this
    catches: `-z` dropped, or the names split at spaces."""
    fixture = f"tests/reference/taef1/{name}"
    (pull_request / fixture).write_text("the committed bytes\n")
    _commit(pull_request)
    _git(pull_request, "update-ref", "refs/remotes/origin/main", "HEAD")
    (pull_request / fixture).write_text("other bytes\n")

    assert _changed_against_main(pull_request) == [fixture]


def test_a_fixture_replaced_by_a_symlink_is_reported(pull_request: Path) -> None:
    """git calls a file that became a symlink a type change, not a modification. The one-line
    bug this catches: `T` dropped from the diff filter."""
    (pull_request / _LATENT).unlink()
    (pull_request / _LATENT).symlink_to("elsewhere.safetensors")

    assert _changed_against_main(pull_request) == [_LATENT]


def test_a_deleted_fixture_is_reported(pull_request: Path) -> None:
    """The one-line bug this catches: `D` dropped from the diff filter."""
    (pull_request / _LATENT).unlink()

    assert _changed_against_main(pull_request) == [_LATENT]


def test_a_renamed_fixture_is_reported_under_its_old_name(pull_request: Path) -> None:
    """git pairs a deleted file with a like added one and calls the two a rename, which the diff
    filter leaves out. The one-line bug this catches: `--no-renames` dropped from the diff, so a
    fixture moved out of the way of its test passes."""
    _git(pull_request, "mv", _LATENT, "tests/reference/taef1/latent_old.safetensors")

    assert _changed_against_main(pull_request) == [_LATENT]


def test_new_fixtures_and_changes_elsewhere_are_not_reported(pull_request: Path) -> None:
    """A new variant brings its own fixtures. The one-line bug this catches: a diff filter that
    also takes added files, or every changed file reported instead of the protected ones."""
    added = pull_request / "tests/reference/taef9/latent.safetensors"
    added.parent.mkdir()
    added.write_text("a new variant\n")
    (pull_request / "src/a.py").write_text("other source\n")

    assert _changed_against_main(pull_request) == []


@pytest.mark.parametrize("name", ["tests/reference_helper.py", "tests/converted_helper.py"])
def test_a_file_beside_the_two_folders_is_not_reported(pull_request: Path, name: str) -> None:
    """Only files inside the folders are the oracle. The one-line bug this catches: a folder in
    `PROTECTED` without its closing slash, which also takes a file whose name starts like it."""
    (pull_request / name).write_text("a helper\n")
    _commit(pull_request)
    _git(pull_request, "update-ref", "refs/remotes/origin/main", "HEAD")
    (pull_request / name).write_text("another helper\n")

    assert _changed_against_main(pull_request) == []


def test_changes_on_main_after_the_branch_point_are_not_reported(pull_request: Path) -> None:
    """The pull request did not make them. The one-line bug this catches: HEAD compared with the
    tip of `origin/main` (`{base}..HEAD`), where a fixture changed on main reads as modified and
    one added there as deleted."""
    branch_point = _git(pull_request, "rev-parse", "HEAD").stdout.strip()
    (pull_request / _LATENT).write_text("regenerated on main\n")
    (pull_request / "tests/converted/taef9.safetensors").write_text("a new variant on main\n")
    _commit(pull_request)
    _git(pull_request, "update-ref", "refs/remotes/origin/main", "HEAD")
    _git(pull_request, "checkout", "-q", branch_point)
    (pull_request / "src/a.py").write_text("other source\n")

    assert _changed_against_main(pull_request) == []


def test_a_local_main_is_the_base_when_there_is_no_remote_one(pull_request: Path) -> None:
    """A repository without a remote has only that. The one-line bug this catches: `main` dropped
    from the refs, so the guard skips there."""
    _git(pull_request, "branch", "main")
    _git(pull_request, "update-ref", "-d", "refs/remotes/origin/main")

    assert _base_ref(pull_request) == "main"


def test_the_remote_main_wins_over_a_local_one_left_behind(pull_request: Path) -> None:
    """A local `main` is often older than the remote one a branch starts from. The one-line bug
    this catches: the two refs tried in the other order, so a fixture changed on main before the
    branch point is reported as a change of this branch."""
    _git(pull_request, "branch", "main")
    (pull_request / _LATENT).write_text("regenerated on main\n")
    _commit(pull_request)
    _git(pull_request, "update-ref", "refs/remotes/origin/main", "HEAD")
    (pull_request / "src/a.py").write_text("other source\n")

    assert _changed_against_main(pull_request) == []


def _outcome_without_a_base(repo: Path) -> BaseException:
    """How the guard ends the test on a checkout with no base ref."""
    _git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    # Both are named: with one alone the other would pass through and end this test instead.
    with pytest.raises((pytest.skip.Exception, pytest.fail.Exception)) as ended:
        _required_base_ref(repo)
    return ended.value


def test_a_missing_base_fails_on_ci(monkeypatch: pytest.MonkeyPatch, pull_request: Path) -> None:
    """GitHub Actions sets `CI=true`. There a skip reads as green, and the guard has checked
    nothing. The one-line bug this catches: the skip left in place on CI, or a message that does
    not say which checkout setting brings the ref."""
    monkeypatch.setenv("CI", "true")

    ended = _outcome_without_a_base(pull_request)

    assert isinstance(ended, pytest.fail.Exception), repr(ended)
    assert "origin/main" in str(ended)
    assert "fetch-depth: 0" in str(ended)


def test_a_missing_base_skips_off_ci(monkeypatch: pytest.MonkeyPatch, pull_request: Path) -> None:
    """A copy of the sources without the project's branches still runs the suite. The one-line
    bug this catches: the failure raised everywhere, not on CI alone."""
    monkeypatch.delenv("CI", raising=False)

    ended = _outcome_without_a_base(pull_request)

    assert isinstance(ended, pytest.skip.Exception), repr(ended)
