import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
HOOK = BACKEND.parent / "scripts" / "lint_edited.py"


def run_hook(file_path: Path | str) -> subprocess.CompletedProcess[str]:
    payload = json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(file_path)}})
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture
def scratch_module() -> Iterator[Path]:
    path = BACKEND / "app" / "_lint_hook_probe.py"
    yield path
    path.unlink(missing_ok=True)


def test_clean_file_passes() -> None:
    result = run_hook(BACKEND / "app" / "core" / "backoff.py")
    assert result.returncode == 0, result.stderr


def test_banned_pattern_blocks_with_the_fix(scratch_module: Path) -> None:
    scratch_module.write_text(
        "import asyncio\n\n\nasync def f() -> None:\n    await asyncio.sleep(1)  # noqa: TID251\n"
    )
    result = run_hook(scratch_module)
    assert result.returncode == 2
    assert "app.core.backoff.wait" in result.stderr


def test_unformatted_file_blocks(scratch_module: Path) -> None:
    scratch_module.write_text("x=1\n")
    result = run_hook(scratch_module)
    assert result.returncode == 2
    assert "Would reformat" in result.stderr or "x = 1" in result.stderr


@pytest.mark.parametrize("path", ["README.md", "C:/elsewhere/file.py", ""])
def test_files_outside_the_linted_trees_are_ignored(path: str) -> None:
    assert run_hook(path).returncode == 0
