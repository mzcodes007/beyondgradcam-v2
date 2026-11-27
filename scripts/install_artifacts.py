"""Install an artifacts.zip from Kaggle into ./artifacts (the previous folder is kept as a backup;
local Arena votes / feedback in app.db are carried over).

    python scripts/install_artifacts.py path/to/artifacts.zip
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(zip_path: Path, dest: Path = ROOT / "artifacts") -> dict:
    if not zip_path.exists():
        raise SystemExit(f"{zip_path} not found")
    tmp = dest.parent / f".artifacts_tmp_{int(time.time())}"
    with zipfile.ZipFile(zip_path) as z:
        bad = [n for n in z.namelist() if n.startswith("/") or ".." in Path(n).parts]
        if bad:
            raise SystemExit(f"refusing to extract unsafe paths: {bad[:3]}")
        z.extractall(tmp)
    src = tmp / "artifacts" if (tmp / "artifacts").exists() else tmp
    if not (src / "demo_cases" / "index.json").exists():
        shutil.rmtree(tmp)
        raise SystemExit("zip does not contain artifacts/demo_cases/index.json")
    if dest.exists():
        if (dest / "app.db").exists():
            shutil.copy(dest / "app.db", src / "app.db")
        backup = dest.parent / f"artifacts.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        dest.rename(backup)
        print(f"previous artifacts moved to {backup}")
    shutil.move(str(src), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)
    meta = json.loads((dest / "models" / "meta.json").read_text())
    n = len(json.loads((dest / "demo_cases" / "index.json").read_text())["cases"])
    print(f"installed {n} demo cases | backbone={meta['backbone']} budget={meta['budget']} "
          f"git={meta['git_hash']} {'SMOKE' if meta['is_smoke'] else 'REAL RUN'}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", nargs="?", default=str(ROOT / "artifacts.zip"))
    install(Path(p.parse_args().zip))


if __name__ == "__main__":
    sys.exit(main())
