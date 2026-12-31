"""
Git steps shared by supervise.py and daily_commit.py: is the repo busy, and
picking up commits GitHub has that this PC doesn't.

This used to be `git pull --rebase --autostash`, which stashes and resets every
changed file on each push. Windows won't replace a file another process has open
(daily.py writing a GIF, say), so git gave up halfway: it had already put other
files back to their committed version, and it left .git/rebase-merge behind,
which made every later pull fail. sync() merges instead, only when GitHub is
ahead, and only touches the files GitHub changed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

LOCK_STALE_S = 15 * 60
AUTOSTASH_STALE_S = 10 * 60


def git_exe() -> str:
    found = shutil.which("git")
    if found:
        return found
    for cand in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files (x86)\Git\cmd\git.exe"):
        if Path(cand).exists():
            return cand
    return "git"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([git_exe(), *args], cwd=repo, capture_output=True, text=True,
                          encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def clear_failed_autostash(repo: Path, gd: Path) -> None:
    """Clear what a failed `--autostash` leaves behind: a rebase-merge folder with
    nothing in it but the stash. `--quit` keeps that stash in `git stash list`.
    A rebase someone is really in the middle of has more files and is left alone."""
    left = gd / "rebase-merge"
    if not left.is_dir() or [p.name for p in left.iterdir()] != ["autostash"]:
        return
    if time.time() - (left / "autostash").stat().st_mtime > AUTOSTASH_STALE_S:
        git(repo, "rebase", "--quit")


def busy_reason(repo: Path) -> str | None:
    gd = Path(git(repo, "rev-parse", "--absolute-git-dir").stdout.strip() or repo / ".git")
    clear_failed_autostash(repo, gd)
    for marker, why in (("rebase-merge", "a rebase"), ("rebase-apply", "a rebase/am"),
                        ("MERGE_HEAD", "a merge"), ("CHERRY_PICK_HEAD", "a cherry-pick"),
                        ("BISECT_LOG", "a bisect")):
        if (gd / marker).exists():
            return f"repo is in the middle of {why}"
    lock = gd / "index.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime > LOCK_STALE_S and not git_running():
        lock.unlink(missing_ok=True)     # left behind by a killed git; nothing is using it
    return None


def git_running() -> bool:
    if sys.platform != "win32":
        return True                      # can't tell cheaply: assume busy, never delete the lock
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq git.exe", "/NH"], capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return "git.exe" in r.stdout


def sync(repo: Path, branch: str = "main") -> str:
    """Merge origin's new commits, if there are any. Returns "" or what went wrong;
    after a failed merge the repo is back where it was."""
    if (why := busy_reason(repo)):
        return why
    f = git(repo, "fetch", "-q", "origin", branch)
    if f.returncode:
        return f"fetch failed: {f.stderr.strip()}"
    if git(repo, "merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD").returncode == 0:
        return ""                        # GitHub has nothing new
    m = git(repo, "merge", "-q", "-m", f"Merge {branch} from GitHub", "FETCH_HEAD")
    if not m.returncode:
        return ""
    git(repo, "merge", "--abort")        # no-op when git refused to start the merge
    return f"merge failed: {(m.stderr + m.stdout).strip()}"
