"""'pack' stage: ONNX export (best effort) + zip artifacts/ into artifacts.zip next to it (< 1.5 GB)."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from core.config import add_common_args, config_from_args, resolve
from core.log import get_logger

log = get_logger("pack")
LIMIT_GB = 1.5
STORED = {".jpg", ".png", ".zip", ".npz", ".pt", ".onnx"}  # already compressed / large binaries


def zip_dir(src: Path, out: Path) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file() and f.name != "app.db":  # never ship local votes/feedback
                z.write(f, Path("artifacts") / f.relative_to(src),
                        compress_type=zipfile.ZIP_STORED if f.suffix in STORED else zipfile.ZIP_DEFLATED)
    return out


def run(cfg, force: bool = False) -> Path:
    art = resolve(cfg, "artifacts")
    try:
        from scripts.export_onnx import run as export_onnx

        export_onnx(cfg, force)
    except Exception as e:  # noqa: BLE001
        log.warning("ONNX export skipped: %s", e)
    out = art.parent / "artifacts.zip"
    zip_dir(art, out)
    gb = out.stat().st_size / 1e9
    log.info("wrote %s (%.2f GB)", out, gb)
    if gb > LIMIT_GB:
        log.warning("artifacts.zip is %.2f GB (> %.1f GB). Drop backbone.onnx or reduce demo.prototypes.", gb, LIMIT_GB)
    return out


def main() -> None:
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    a = p.parse_args()
    run(config_from_args(a), a.force)


if __name__ == "__main__":
    main()
