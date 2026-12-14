from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

import ui
from common import load_records

MARGIN = 18 * mm
WIDTH = 174 * mm

base = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=base["Normal"], fontSize=9, leading=13, textColor=colors.black)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=18, leading=22)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=11, spaceBefore=14, spaceAfter=5)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=10)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Helvetica-Bold")
NOTE = ParagraphStyle("note", parent=BODY, fontSize=8, leading=11)


def table(rows, widths):
    body = [[Paragraph(escape(str(c)), HEAD) for c in rows[0]]]
    body += [[Paragraph(escape(str(c)), CELL) for c in row] for row in rows[1:]]
    t = Table(body, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def page_frame(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.line(MARGIN, 14 * mm, width - MARGIN, 14 * mm)
    canvas.drawString(MARGIN, 9 * mm, f"{ui.BRAND} - {ui.TAGLINE}")
    canvas.drawRightString(width - MARGIN, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def create_pdf(df):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=18 * mm, bottomMargin=20 * mm, title=f"{ui.BRAND} inspection report")
    s = ui.summary(df)
    parts = ui.component_rows(df)

    share = lambda n: f"{n / s['total'] * 100:.0f}%" if s["total"] else "-"
    story = [
        Paragraph(f"{ui.BRAND} Inspection Report", TITLE),
        Paragraph(f"{ui.TAGLINE} | Generated {datetime.now():%d %B %Y, %H:%M}", BODY),
        Spacer(1, 8),
        Paragraph(
            f"This report covers {s['total']} saved inspection(s). "
            + (f"Of the {s['accepted'] + s['rejected']} assessed, {s['rejected']} were rejected "
               f"(defect rate {s['defect_rate']:.1f}%). " if s["accepted"] + s["rejected"] else "")
            + f"{s['review']} inspection(s) still need manual review.", BODY),
        Paragraph("Outcome summary", H2),
        table([["Outcome", "Inspections", "Share"],
               ["Accepted", s["accepted"], share(s["accepted"])],
               ["Rejected", s["rejected"], share(s["rejected"])],
               ["Review required", s["review"], share(s["review"])],
               ["Total", s["total"], "100%" if s["total"] else "-"]],
              [90 * mm, 42 * mm, 42 * mm]),
    ]

    exploded = df.assign(Component=df["Part Type"].str.split(r",\s*", regex=True)).explode("Component").reset_index(drop=True)
    counts = pd.crosstab(exploded["Component"], exploded["Status"]).reindex(columns=list(ui.STATUS_COLORS), fill_value=0)
    rows = [["Component", "Inspections", "Accepted", "Rejected", "Review"]]
    rows += [[name, int(r.sum()), int(r["Accepted"]), int(r["Rejected"]), int(r["Review Required"])]
             for name, r in counts.iterrows()]
    story += [Paragraph("By component", H2), table(rows, [54 * mm, 30 * mm, 30 * mm, 30 * mm, 30 * mm])]

    story.append(Paragraph("Defects found", H2))
    found = parts[parts["Finding"] == "Defect"].copy() if not parts.empty else parts
    if found.empty:
        story.append(Paragraph("No defects have been recorded.", BODY))
    else:
        found["Defect Type"] = found["Defect Type"].replace("", "Unclassified").str.split(r",\s*", regex=True)
        found = found.explode("Defect Type")
        grouped = found.groupby(["Component", "Defect Type"]).size().reset_index(name="Count")
        rows = [["Component", "Defect type", "Count"]] + grouped.values.tolist()
        story.append(table(rows, [64 * mm, 70 * mm, 40 * mm]))

    story.append(Paragraph("Recent inspections", H2))
    recent = df.sort_values("Date & Time", ascending=False, na_position="last").head(20)
    rows = [["ID", "Date", "Components", "Result", "Finding"]]
    for _, rec in recent.iterrows():
        when = rec["Date & Time"]
        rows.append([rec["Inspection ID"], f"{when:%d %b %Y %H:%M}" if when == when else "-",
                     rec["Part Type"], rec["Result"], rec.get("Fault") or ""])
    story.append(table(rows, [20 * mm, 30 * mm, 28 * mm, 28 * mm, 68 * mm]))

    story += [Spacer(1, 12), Paragraph(
        "Review-required inspections are excluded from the accepted and rejected counts. Defect types "
        "(rust, scratch, broken) are screening results and must be confirmed by manual inspection.", NOTE)]

    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return buffer.getvalue()


def show():
    ui.header("Reports", "Download a printable summary or the raw inspection records")

    records = load_records()
    if records is None or records.empty or "Result" not in records.columns:
        st.info("There are no inspection records to report on yet.")
        return

    df = ui.prepare(records)
    ui.summary_cards(df)
    st.write("")

    pdf_col, csv_col = st.columns(2)
    with pdf_col, st.container(border=True):
        st.subheader("PDF summary")
        st.caption("A plain black and white report: outcomes, components, defects found and recent inspections.")
        try:
            st.download_button("Download PDF report", data=create_pdf(df),
                               file_name="machineye_inspection_report.pdf", mime="application/pdf",
                               type="primary", width="stretch")
        except Exception as error:
            st.error(f"Could not build the PDF: {error}")

    with csv_col, st.container(border=True):
        st.subheader("Raw records (CSV)")
        st.caption("Every saved inspection with its result, finding and detection details.")
        st.download_button("Download CSV", data=df.drop(columns=["Status"]).to_csv(index=False).encode("utf-8"),
                           file_name="machineye_inspection_records.csv", mime="text/csv", width="stretch")
