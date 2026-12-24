"""
Trainers share TRAINING.md, so an atomic write must survive another process
holding the file for a moment (on Windows os.replace then raises PermissionError).

    ..\\..\\..\\.venv-sim\\Scripts\\python test_atomic_write.py
"""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

FLYLAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYLAB))
if "physics" not in sys.modules:   # run without FlyGym/MuJoCo (CI): physics is not used here
    try:
        import flygym  # noqa: F401
    except ImportError:
        import types
        sys.modules["physics"] = types.ModuleType("physics")
import train_brains as TB          # noqa: E402


def _write_with_failures(failures: int):
    """Write a file while the first `failures` os.replace calls are refused."""
    real_replace, temp_names = os.replace, []

    def flaky(src, dst):
        temp_names.append(Path(src).name)
        if len(temp_names) <= failures:
            raise PermissionError(13, "Access is denied")
        real_replace(src, dst)

    folder = Path(tempfile.mkdtemp())
    target = folder / "TRAINING.md"
    target.write_text("old", encoding="utf-8")
    error = None
    with mock.patch.object(TB.os, "replace", flaky), mock.patch.object(TB.time, "sleep"):
        try:
            TB._atomic_write(target, "new")
        except PermissionError as exc:
            error = exc
    return target, temp_names, error


def test_retries_while_another_process_holds_the_file():
    target, _, error = _write_with_failures(3)
    assert error is None
    assert target.read_text(encoding="utf-8") == "new"


def test_temp_file_is_private_to_the_process():
    _, temp_names, _ = _write_with_failures(0)
    assert str(os.getpid()) in temp_names[0]


def test_permanent_refusal_is_raised_and_leaves_no_temp_file():
    target, _, error = _write_with_failures(10_000)
    assert isinstance(error, PermissionError)
    assert target.read_text(encoding="utf-8") == "old"
    assert list(target.parent.iterdir()) == [target]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
