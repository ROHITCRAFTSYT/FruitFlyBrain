"""
Picking up GitHub's commits must never leave the repo stuck or roll back files
the trainers are writing. `git pull --rebase --autostash` did both: when it hit
a GIF another process still had open, it died after stashing, reset part of the
working tree and left a .git/rebase-merge behind that blocked every later pull.
Runs against throwaway repos, never the real one.

    ..\\..\\..\\.venv-sim\\Scripts\\python -m pytest test_git_sync.py
"""
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import daily_commit as DC  # noqa: E402
import git_sync as GS  # noqa: E402

LONG_AGO = time.time() - 3600


def sh(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text)
    sh(repo, "add", name)
    sh(repo, "commit", "-q", "-m", f"{name}={text}")


@pytest.fixture
def pc_and_other(tmp_path: Path):
    """Two clones of one origin: the training PC, and wherever a PR gets merged."""
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", "origin.git")
    clones = []
    for name in ("pc", "other"):
        sh(tmp_path, "clone", "-q", "origin.git", name)
        clone = tmp_path / name
        for key, val in (("user.name", "Test"), ("user.email", "test@example.com"), ("commit.gpgsign", "false"),
                         ("core.autocrlf", "false")):
            sh(clone, "config", key, val)
        clones.append(clone)
        if name == "pc":
            sh(clone, "checkout", "-q", "-B", "main")
            for f in ("status.json", "code.py", "clip.gif"):
                commit(clone, f, "1")
            sh(clone, "push", "-q", "origin", "main")
    return clones


def leave_autostash(repo: Path, when: float) -> Path:
    """The state a failed `git pull --rebase --autostash` leaves behind."""
    (repo / "clip.gif").write_text("half written")
    stash = sh(repo, "stash", "create")
    sh(repo, "checkout", "-q", "--", "clip.gif")
    d = repo / ".git" / "rebase-merge"
    d.mkdir()
    (d / "autostash").write_text(stash + "\n")
    os.utime(d / "autostash", (when, when))
    return d


def test_sync_picks_up_github_and_keeps_files_being_written(pc_and_other):
    pc, other = pc_and_other
    commit(other, "code.py", "2")
    sh(other, "push", "-q", "origin", "main")
    commit(pc, "status.json", "2")                       # hourly progress commit ...
    (pc / "status.json").write_text("3")                 # ... and the trainer has already written on
    with open(pc / "clip.gif", "w") as gif:              # another process is rewriting the GIF
        assert GS.sync(pc) == ""
        assert (pc / "status.json").read_text() == "3"
        gif.write("new")
    assert (pc / "code.py").read_text() == "2"
    sh(pc, "push", "-q", "origin", "HEAD")               # GitHub accepts it: nothing was behind
    assert sh(pc, "stash", "list") == ""


def test_sync_does_nothing_when_github_is_not_ahead(pc_and_other):
    pc, _ = pc_and_other
    commit(pc, "status.json", "2")
    head = sh(pc, "rev-parse", "HEAD")
    assert GS.sync(pc) == ""
    assert sh(pc, "rev-parse", "HEAD") == head


def test_conflict_is_reported_and_undone(pc_and_other):
    pc, other = pc_and_other
    commit(other, "code.py", "theirs")
    sh(other, "push", "-q", "origin", "main")
    commit(pc, "code.py", "ours")
    head = sh(pc, "rev-parse", "HEAD")
    (pc / "status.json").write_text("3")
    assert "merge" in GS.sync(pc)
    assert sh(pc, "rev-parse", "HEAD") == head
    assert (pc / "code.py").read_text() == "ours"
    assert (pc / "status.json").read_text() == "3"
    assert DC.busy_reason(pc) is None                    # not left in the middle of a merge


def test_unreachable_github_is_reported(pc_and_other):
    pc, _ = pc_and_other
    sh(pc, "remote", "set-url", "origin", str(pc.parent / "gone.git"))
    assert "fetch" in GS.sync(pc)


def test_leftover_autostash_is_cleared_and_kept_as_a_stash(pc_and_other):
    pc, other = pc_and_other
    commit(other, "code.py", "2")
    sh(other, "push", "-q", "origin", "main")
    left = leave_autostash(pc, LONG_AGO)
    assert GS.sync(pc) == ""
    assert not left.exists()
    assert (pc / "code.py").read_text() == "2"
    assert sh(pc, "show", "stash@{0}:clip.gif") == "half written"


def test_running_or_real_rebase_is_left_alone(pc_and_other):
    pc, _ = pc_and_other
    left = leave_autostash(pc, time.time())              # just created: a git may still be working on it
    assert "rebase" in GS.sync(pc)
    assert left.exists()
    os.utime(left / "autostash", (LONG_AGO, LONG_AGO))
    (left / "git-rebase-todo").write_text("")            # a rebase someone is in the middle of
    assert "rebase" in GS.sync(pc)
    assert left.exists()


def test_daily_commit_recovers_instead_of_skipping_the_day(pc_and_other):
    pc, _ = pc_and_other
    flylab = pc / "projects" / "09_flylab"
    (flylab / "training").mkdir(parents=True)
    leave_autostash(pc, LONG_AGO)
    res = DC.run(pc, flylab, today=date(2027, 1, 1), is_optimal=lambda st: True, retries=1, wait_s=0)
    assert res.startswith("committed"), res
