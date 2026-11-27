"""Grounded natural-language report from a case's evidence JSON.

Default: a deterministic template. Optional LLM mode (``ANTHROPIC_API_KEY`` set and
``mode='llm'``): only the structured evidence is sent, the reply must follow a JSON schema, and any
sentence citing a number that does not appear in the evidence is rejected. Every failure falls
back to the template. The research-use disclaimer is always appended.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from core.log import get_logger
from core.provenance import DISCLAIMER

log = get_logger("narrative")
DEFAULT_MODEL = os.environ.get("MORPHSAL_LLM_MODEL", "claude-sonnet-5-5")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def template_report(ev: dict) -> dict:
    """Deterministic report; every number is read from ``ev``."""
    pr = ev.get("prediction", {})
    p = pr.get("prob")
    decision = pr.get("decision", "unknown")
    lines = []
    head = {"cancer": "Findings are consistent with colorectal adenocarcinoma",
            "benign": "No convincing evidence of adenocarcinoma was found",
            "defer": "The model is uncertain and defers this case to a pathologist"}.get(decision, "Model output")
    lines.append(f"{head} (calibrated probability of cancer {_pct(p)}"
                 + (f", ensemble ± {pr['prob_std']:.2f}" if pr.get("prob_std") is not None else "") + ").")
    if pr.get("conformal_set"):
        lines.append(f"The 90% conformal prediction set is {{{', '.join(pr['conformal_set'])}}}.")
    ood = pr.get("ood") or {}
    if ood.get("flag"):
        lines.append(f"Warning: the slide looks out-of-distribution ({ood.get('reason', 'unusual appearance')}); "
                     "treat the prediction with extra caution.")
    cw = ev.get("concepts") or {}
    if cw.get("available"):
        pos = [c for c in cw["concepts"] if c["contribution"] > 0][:2]
        neg = [c for c in cw["concepts"] if c["contribution"] < 0][:1]
        if pos:
            lines.append("The decision is driven mainly by " + " and ".join(
                f"{c['name'].lower()} evidence ({c['activation']:.2f})" for c in pos) + ".")
        if neg:
            lines.append(f"{neg[0]['name']} evidence ({neg[0]['activation']:.2f}) argues against cancer.")
    top = ev.get("top_cells") or []
    if top:
        tissues = sorted({t["tissue_pred"] for t in top[:5]})
        lines.append(f"The most salient regions (MorphSal map) are predicted as {', '.join(tissues)} tissue.")
    cf = ev.get("counterfactual") or {}
    if cf.get("found"):
        lines.append(f"Counterfactual: removing the {cf['size']} most salient patches lowers the probability "
                     f"from {_pct(cf['p_original'])} to {_pct(cf['p_flipped'])}, so the decision rests on a "
                     "small, identifiable set of regions.")
    bm = ev.get("biomarkers") or {}
    if bm.get("tumor_fraction_pred") is not None and decision != "benign":
        s = f"Research biomarkers: estimated tumor fraction {_pct(bm['tumor_fraction_pred'])}"
        if bm.get("tsr_pred") is not None:
            s += f", tumor–stroma ratio {bm['tsr_pred']:.2f} ({'stroma-high' if bm.get('tsr_high_pred') else 'stroma-low'})"
        if bm.get("til_pred") is not None:
            s += f", TIL proximity {bm['til_pred']:.2f}"
        lines.append(s + ".")
    return {"mode": "template", "summary": lines[0], "sentences": lines, "disclaimer": DISCLAIMER,
            "text": " ".join(lines) + f"\n\n{DISCLAIMER}"}


_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")


def _numbers_in(obj: Any) -> set[str]:
    """All numbers in the evidence, in the forms a sentence may cite them (raw, 2dp, percent)."""
    out: set[str] = set()

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            x = float(o)
            out.update({str(o), f"{x:.0f}", f"{x:.1f}", f"{x:.2f}", f"{x:.3f}"})
            if 0 <= x <= 1:
                out.update({f"{100 * x:.0f}%", f"{100 * x:.1f}%", f"{100 * x:.0f}", f"{100 * x:.1f}"})
    walk(obj)
    return out


def grounded(sentence: str, allowed: set[str]) -> bool:
    for n in _NUM.findall(sentence):
        if n not in allowed and n.rstrip("%") not in allowed and n not in {"90%", "90", "0.10", "9", "1", "2", "3"}:
            return False
    return True


SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"},
                   "sentences": {"type": "array", "items": {"type": "string"}}},
    "required": ["summary", "sentences"],
    "additionalProperties": False,
}

SYSTEM = ("You write short pathology-style research reports for a colorectal cancer classifier. Use only the "
          "facts in the evidence JSON; cite numbers exactly as they appear (probabilities may be shown as "
          "percentages). Do not add diagnoses, treatment advice or facts not in the evidence. 4-7 sentences, "
          "plain language a pathologist would use.")


def llm_report(ev: dict, model: str = DEFAULT_MODEL) -> dict:
    """LLM narrative with schema-constrained output and number grounding; template on any failure."""
    fallback = template_report(ev)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return fallback
    try:
        import anthropic

        client = anthropic.Anthropic(timeout=30.0)
        resp = client.beta.messages.create(
            model=model, max_tokens=2000, system=SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": "Evidence JSON:\n" + json.dumps(ev, default=str)}],
        )
        if resp.stop_reason in ("refusal", "max_tokens"):
            log.warning("LLM stop_reason=%s; using template", resp.stop_reason)
            return fallback
        text = next((b.text for b in resp.content if b.type == "text"), "")
        data = json.loads(text)
        allowed = _numbers_in(ev)
        sentences = [s for s in data["sentences"] if grounded(s, allowed)]
        rejected = len(data["sentences"]) - len(sentences)
        if not sentences or not grounded(data["summary"], allowed):
            log.warning("LLM output failed number grounding; using template")
            return fallback
        return {"mode": "llm", "model": resp.model, "summary": data["summary"], "sentences": sentences,
                "rejected_sentences": rejected, "disclaimer": DISCLAIMER,
                "text": " ".join(sentences) + f"\n\n{DISCLAIMER}"}
    except Exception as e:  # noqa: BLE001 - any failure → deterministic template
        log.warning("LLM narrative failed (%s: %s); using template", type(e).__name__, e)
        return fallback


def report(ev: dict, mode: str = "template") -> dict:
    return llm_report(ev) if mode == "llm" else template_report(ev)
