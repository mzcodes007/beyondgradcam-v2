"""Cross-platform task runner (Windows has no make). Mirrors the Makefile targets.

    python tasks.py setup | smoke | test | api | web | dev | demo [artifacts.zip] | docker | bundle | lint
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
NPM = shutil.which("npm") or "npm"


def sh(cmd: list[str], cwd: Path = ROOT) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=cwd, env=ENV)


def setup() -> int:
    return sh([PY, "-m", "pip", "install", "-r", "requirements-dev.txt"]) or sh([NPM, "install"], ROOT / "web")


def smoke() -> int:
    return sh([PY, "kaggle/run_all.py", "--budget", "smoke"])


def test() -> int:
    return sh([PY, "-m", "pytest", "-q", "tests"])


def lint() -> int:
    return sh([PY, "-m", "ruff", "check", "."])


def api() -> int:
    return sh([PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"])


def web() -> int:
    return sh([NPM, "run", "dev"], ROOT / "web")


def dev() -> int:
    a = subprocess.Popen([PY, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"], cwd=ROOT, env=ENV)
    try:
        return sh([NPM, "run", "dev"], ROOT / "web")
    finally:
        a.terminate()


def demo(zip_path: str | None = None) -> int:
    z = Path(zip_path) if zip_path else ROOT / "artifacts.zip"
    if z.exists():
        rc = sh([PY, "scripts/install_artifacts.py", str(z)])
        if rc:
            return rc
    elif not (ROOT / "artifacts" / "demo_cases" / "index.json").exists():
        print(f"No {z} and no installed artifacts. Run `python tasks.py smoke` or pass artifacts.zip.")
        return 1
    ENV["DEMO_MODE"] = "1"
    return dev()


def docker() -> int:
    return sh(["docker", "compose", "up", "--build"])


def bundle() -> int:
    return sh([PY, "scripts/make_kaggle_bundle.py"])


TASKS = {f.__name__: f for f in (setup, smoke, test, lint, api, web, dev, demo, docker, bundle)}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        sys.exit(1)
    sys.exit(TASKS[sys.argv[1]](*sys.argv[2:]))
