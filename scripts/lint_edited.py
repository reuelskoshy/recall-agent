"""PostToolUse hook: lint the file Claude just edited.

Reads the hook payload from stdin. Exit 0 when clean or not a linted file,
2 with the lint output on stderr when there are errors (Claude sees it and must
fix them), 1 when the linter itself could not run (shown to the user only).
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
TIMEOUT_S = 90


def commands(path: Path) -> tuple[Path, list[list[str]]] | None:
    if path.suffix == ".py" and path.is_relative_to(BACKEND):
        rel = str(path.relative_to(BACKEND))
        ruff = ["uv", "run", "--frozen", "ruff"]
        return BACKEND, [
            [*ruff, "check", "--ignore-noqa", "--output-format", "concise", rel],
            [*ruff, "format", "--check", "--diff", rel],
        ]
    skipped = {"node_modules", "dist"}
    if (
        path.suffix in {".ts", ".tsx", ".js"}
        and path.is_relative_to(FRONTEND)
        and not skipped & set(path.relative_to(FRONTEND).parts)
    ):
        eslint = str(FRONTEND / "node_modules" / "eslint" / "bin" / "eslint.js")
        return FRONTEND, [["node", eslint, "--max-warnings", "0", str(path)]]
    return None


def main() -> int:
    payload = json.load(sys.stdin)
    file_path = payload.get("tool_input", {}).get("file_path")
    if not file_path:
        return 0
    path = Path(file_path).resolve()
    plan = commands(path)
    if plan is None or not path.exists():
        return 0
    cwd, cmds = plan
    failures = []
    for cmd in cmds:
        try:
            result = subprocess.run(
                cmd, cwd=cwd, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Lint hook could not run {cmd[0]}: {exc}", file=sys.stderr)
            return 1
        if result.returncode != 0:
            failures.append((result.stdout + result.stderr).strip())
    if failures:
        print(f"Lint errors in {path.relative_to(ROOT)}. Fix them now:", file=sys.stderr)
        print("\n\n".join(failures), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
