"""Server-side PDF case report (ReportLab): images, numbers, narrative, disclaimer, timestamp."""
from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.provenance import DISCLAIMER, SMOKE_WATERMARK


def _watermark(canvas, doc, smoke: bool) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.grey)
    canvas.drawString(15 * mm, 10 * mm, f"MorphSal Studio · {DISCLAIMER}")
    canvas.drawRightString(195 * mm, 10 * mm, f"page {doc.page}")
    if smoke:
        canvas.setFont("Helvetica-Bold", 44)
        canvas.setFillColor(colors.Color(1, 0, 0, alpha=0.12))
        canvas.translate(105 * mm, 150 * mm)
        canvas.rotate(35)
        canvas.drawCentredString(0, 0, "SMOKE TEST – NOT REAL")
    canvas.restoreState()


def build_pdf(ev: dict, case_dir: Path) -> bytes:
    buf = io.BytesIO()
    smoke = bool(ev.get("is_smoke"))
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm,
                            bottomMargin=18 * mm, title=f"MorphSal report {ev.get('id')}")
    ss = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8.5, leading=11)
    story = [Paragraph("MorphSal Studio — case report", ss["Title"])]
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Paragraph(f"Case <b>{ev.get('id')}</b> · source {ev.get('source', 'upload')} · generated {ts}", small))
    if smoke:
        story.append(Paragraph(f"<font color='red'><b>{SMOKE_WATERMARK}</b></font>", ss["BodyText"]))
    story.append(Paragraph(f"<font color='#B00020'><b>{DISCLAIMER}</b></font>", small))
    story.append(Spacer(1, 4 * mm))
    imgs = []
    for name, cap in (("mosaic.jpg", "Slide"), ("maps/morphsal.png", "MorphSal saliency"),
                      ("maps/gt.png", "Ground-truth tissue map")):
        f = case_dir / name
        if f.exists():
            imgs.append([Image(str(f), width=58 * mm, height=58 * mm), Paragraph(cap, small)])
    if imgs:
        t = Table([[i[0] for i in imgs], [i[1] for i in imgs]])
        t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story += [t, Spacer(1, 4 * mm)]
    pr = ev["prediction"]
    rows = [["Calibrated P(cancer)", f"{pr['prob']:.3f} (ensemble ± {pr['prob_std']:.3f})"],
            ["Conformal set (α = {:.2f})".format(pr["conformal"]["alpha"]), "{" + ", ".join(pr["conformal_set"]) + "}"],
            ["Decision", {"defer": "Uncertain – defer to pathologist"}.get(pr["decision"], pr["decision"].capitalize())],
            ["OOD check", ("FLAGGED: " + (pr["ood"]["reason"] or "")) if pr["ood"]["flag"] else "within distribution"]]
    bm = ev.get("biomarkers", {})
    if bm.get("tumor_fraction_pred") is not None:
        rows.append(["Tumor fraction (research)", f"{bm['tumor_fraction_pred']:.1%}"])
    if bm.get("tsr_pred") is not None:
        rows.append(["Tumor–stroma ratio (research)", f"{bm['tsr_pred']:.2f} ({'stroma-high' if bm['tsr_high_pred'] else 'stroma-low'})"])
    if bm.get("til_pred") is not None:
        rows.append(["TIL proximity (research)", f"{bm['til_pred']:.2f}"])
    cf = ev.get("counterfactual", {})
    if cf.get("found"):
        rows.append(["Minimal evidence set", f"{cf['size']} patches (P {cf['p_original']:.2f} → {cf['p_flipped']:.2f})"])
    if ev.get("gt"):
        rows.append(["Ground truth (test mosaic)", "cancer" if ev["gt"]["label"] else "benign"])
    t = Table(rows, colWidths=[60 * mm, 115 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    story += [t, Spacer(1, 4 * mm)]
    cw = ev.get("concepts", {})
    if cw.get("available"):
        crow = [["Tissue concept", "activation", "contribution to logit"]] + [
            [c["name"], f"{c['activation']:.2f}", f"{c['contribution']:+.2f}"] for c in cw["concepts"][:6]]
        t = Table(crow, colWidths=[85 * mm, 35 * mm, 55 * mm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black)]))
        story += [Paragraph("Concept attributions", ss["Heading3"]), t, Spacer(1, 3 * mm)]
    story.append(Paragraph("Narrative", ss["Heading3"]))
    for s in ev.get("narrative", {}).get("sentences", []):
        story.append(Paragraph(s, small))
    story += [Spacer(1, 4 * mm), Paragraph(f"Model: {pr['model']}. Provenance: {ev.get('provenance', {})}", small)]
    doc.build(story, onFirstPage=lambda c, d: _watermark(c, d, smoke), onLaterPages=lambda c, d: _watermark(c, d, smoke))
    return buf.getvalue()
