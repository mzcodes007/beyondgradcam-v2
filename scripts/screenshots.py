"""Playwright screenshots of every Studio screen (README + UI verification).
Requires the API (:8000) and web app (:3000) to be running.

    python scripts/screenshots.py [--base http://localhost:3000]
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:3000")
    a = p.parse_args()
    cases = json.load(urllib.request.urlopen(f"{a.base}/api/cases"))["cases"]
    tp = next((c for c in cases if c["category"] == "TP"), cases[0])
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        shots = [("library", "/", None), ("viewer", f"/case/{tp['id']}", None),
                 ("viewer_compare", f"/case/{tp['id']}", "c"), ("benchmarks", "/benchmarks", None),
                 ("arena", "/arena", None), ("feedback", "/feedback", None), ("analyze", "/analyze", None),
                 ("model_card", "/docs/MODEL_CARD", None)]
        for name, path, key in shots:
            page.goto(a.base + path, wait_until="networkidle")
            page.wait_for_timeout(2500)
            if key:
                page.keyboard.press(key)
                page.wait_for_timeout(2000)
            page.screenshot(path=str(OUT / f"{name}.png"))
            print("saved", name)
        # inspector: click the centre of the most salient cell
        page.goto(f"{a.base}/case/{tp['id']}", wait_until="networkidle")
        page.wait_for_timeout(2500)
        page.keyboard.press("?")
        page.keyboard.press("?")
        box = page.locator(".openseadragon-canvas").first.bounding_box()
        if box:
            page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
            page.wait_for_timeout(6000)
            page.screenshot(path=str(OUT / "inspector.png"))
            print("saved inspector")
        b.close()
    print("console errors:", errors or "none")


if __name__ == "__main__":
    main()
