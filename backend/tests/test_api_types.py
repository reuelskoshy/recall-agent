import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent


def test_generated_frontend_types_match_the_api() -> None:
    result = subprocess.run(
        [sys.executable, str(BACKEND.parent / "scripts" / "gen_api_types.py"), "--check"],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
