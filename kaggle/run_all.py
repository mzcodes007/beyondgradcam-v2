"""End-to-end pipeline runner (Kaggle or local).

Stages: discover → extract → tissue_head → mosaics → train → calibrate → xai → eval → figures →
demo_cases → pack. Each stage is idempotent and resumable: finished stages are skipped
(marker in ``{work}/stages``) unless ``--force`` / ``--force-stage``. Wall-clock is logged.

    python kaggle/run_all.py --budget fast
    python kaggle/run_all.py --budget smoke                 # local CPU check, watermarked
    python kaggle/run_all.py --budget fast --until train    # stop after training
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.config import load_config, resolve  # noqa: E402
from core.log import get_logger  # noqa: E402
from core.provenance import read_results, seed_everything, write_results  # noqa: E402

log = get_logger("run_all")

# stage name -> (module, function, accepts force)
STAGES: list[tuple[str, str, str]] = [
    ("discover", "data.discover", "run"),
    ("extract", "features.extract", "run"),
    ("tissue_head", "train.train_tissue", "run"),
    ("mosaics", "data.mosaic", "run"),
    ("train", "train.train_mil", "run"),
    ("calibrate", "trust.fit", "run"),
    ("xai", "xai.run_xai", "run"),
    ("eval", "eval.run_eval", "run"),
    ("figures", "eval.make_report_tables", "run_with_figures"),
    ("demo_cases", "scripts.build_demo_cases", "run"),
    ("pack", "scripts.pack_artifacts", "run"),
]
NAMES = [s[0] for s in STAGES]


def _call(mod: str, fn: str, cfg, force: bool):
    f = getattr(importlib.import_module(mod), fn)
    try:
        return f(cfg, force)
    except TypeError as e:
        if "positional argument" not in str(e):
            raise
        return f(cfg)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budget", default="fast")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--force", action="store_true", help="redo every stage")
    p.add_argument("--force-stage", action="append", default=[], help="redo this stage (repeatable)")
    p.add_argument("--from", dest="start", choices=NAMES, default=NAMES[0])
    p.add_argument("--until", choices=NAMES, default=NAMES[-1])
    a = p.parse_args()

    cfg = load_config(a.budget, a.overrides)
    seed_everything(cfg.seed)
    marks = resolve(cfg, "work") / "stages"
    marks.mkdir(parents=True, exist_ok=True)
    i0, i1 = NAMES.index(a.start), NAMES.index(a.until)
    timings: dict[str, float | str] = {}
    t_all = time.time()
    status = "ok"
    for name, mod, fn in STAGES[i0:i1 + 1]:
        force = a.force or name in a.force_stage
        mark = marks / f"{name}.done"
        if mark.exists() and not force:
            log.info("⏭  %-11s already done (%s)", name, mark.read_text().strip())
            timings[name] = "skipped"
            continue
        log.info("━━━ stage %-11s ━━━", name)
        t0 = time.time()
        try:
            _call(mod, fn, cfg, force)
        except Exception:
            status = f"failed at {name}"
            log.error("stage %s failed:\n%s", name, traceback.format_exc())
            timings[name] = f"FAILED after {time.time() - t0:.0f}s"
            break
        timings[name] = round(time.time() - t0, 1)
        mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        log.info("stage %s done in %.1fs (total %.1f min)", name, timings[name], (time.time() - t_all) / 60)

    summary = {"status": status, "budget": a.budget, "stage_seconds": timings,
               "total_minutes": round((time.time() - t_all) / 60, 2), "headline": headline(cfg)}
    write_results(resolve(cfg, "results") / "run_summary.json", summary, cfg)
    print_summary(summary, bool(cfg.is_smoke))
    return 0 if status == "ok" else 1


def headline(cfg) -> dict:
    res = read_results(resolve(cfg, "results") / "headline.json")
    return {k: v for k, v in (res or {}).items() if not k.startswith("_")}


def print_summary(s: dict, smoke: bool) -> None:
    bar = "=" * 64
    print(f"\n{bar}\n BeyondGradCAM 2.0 run summary — budget={s['budget']} status={s['status']}")
    if smoke:
        print(" ⚠  SMOKE TEST – NOT REAL RESULTS")
    print(bar)
    for k, v in s["stage_seconds"].items():
        print(f"  {k:<12} {v if isinstance(v, str) else f'{v:8.1f}s'}")
    print(f"  {'TOTAL':<12} {s['total_minutes']:8.2f} min")
    if s["headline"]:
        print("-" * 64)
        for k, v in s["headline"].get("values", s["headline"]).items():
            print(f"  {k:<22} {v}")
    print(bar)
    sys.stdout.flush()
    _ = json  # keep import for downstream tooling


if __name__ == "__main__":
    raise SystemExit(main())
