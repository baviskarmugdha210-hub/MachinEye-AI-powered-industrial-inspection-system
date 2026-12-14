import altair as alt
import pandas as pd
import streamlit as st

import config

BRAND = "MachinEye"
TAGLINE = "Smart Machine-Part Inspection System"

ACCEPTED = {"PROPER", "ACCEPT", "ACCEPTED", "PASS"}
REJECTED = {"ANOMALY", "REJECT", "REJECTED", "FAIL", "DEFECT"}

NAVY = "#12305a"
BLUE = "#1f5fa8"
STATUS_COLORS = {"Accepted": "#1f9d6b", "Rejected": "#d64545", "Review Required": "#8b99a8"}
STATUS_SCALE = alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))


# ---------- page furniture ----------

def header(title, subtitle=""):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def hero(s=None):
    panel = ""
    if s:
        panel = (
            '<div class="hero-panel">'
            f'<div class="hero-num">{s["total"]:,}</div><div class="hero-lab">Inspections</div>'
            f'<div class="hero-num">{s["defect_rate"]:.1f}%</div><div class="hero-lab" style="margin:0">Defect rate</div>'
            '</div>'
        )
    chips = "".join(f'<span class="chip">{name}</span>' for name in config.COMPONENTS)
    st.markdown(
        '<div class="hero"><div class="hero-main">'
        '<div class="hero-eyebrow">Industrial quality control</div>'
        f'<div class="hero-name">{BRAND}</div><div class="hero-tag">{TAGLINE}</div>'
        '<div class="hero-text">Upload a photo or point a camera at your parts and MachinEye finds every '
        'bearing, bolt, gear and nut in view. Each part is screened for rust, scratches and breakage, the '
        'reason for every finding is shown, and each inspection ends in an Accept, Reject or Review decision '
        'that is saved with its annotated image. Findings are screening signals, so a trained inspector '
        'confirms every rejection.</div>'
        f'<div>{chips}</div></div>{panel}</div>',
        unsafe_allow_html=True,
    )


def steps(items):
    for col, (n, title, text) in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="step"><span class="step-num">{n}</span>'
            f'<div class="step-title">{title}</div><div class="step-text">{text}</div></div>',
            unsafe_allow_html=True,
        )


def cards(items):
    for col, (label, value, note, color) in zip(st.columns(len(items)), items):
        col.markdown(
            f'<div class="stat" style="--c:{color}"><div class="stat-label">{label}</div>'
            f'<div class="stat-value">{value}</div><div class="stat-note">{note}</div></div>',
            unsafe_allow_html=True,
        )


def badge(text, color=None):
    color = color or STATUS_COLORS.get(text, "#8b99a8")
    return f'<span class="badge" style="background:{color}">{text}</span>'


def verdict_banner(result, text):
    status = classify(result)
    st.markdown(
        f'<div class="verdict" style="background:{STATUS_COLORS[status]}">'
        f'<div class="verdict-title">{str(result).upper()}</div><div class="verdict-text">{text}</div></div>',
        unsafe_allow_html=True,
    )


# ---------- data preparation ----------

def classify(value):
    value = str(value).strip().upper()
    if value in ACCEPTED:
        return "Accepted"
    if value in REJECTED:
        return "Rejected"
    return "Review Required"


def prepare(records):
    df = records.copy()
    df["Result"] = df["Result"].fillna("REVIEW REQUIRED").astype(str).str.strip()
    df["Status"] = df["Result"].map(classify)
    df["Part Type"] = df.get("Part Type", pd.Series("Unknown", index=df.index))
    df["Part Type"] = df["Part Type"].fillna("Unknown").astype(str)
    if "Date & Time" in df.columns:
        df["Date & Time"] = pd.to_datetime(df["Date & Time"], errors="coerce")
    else:
        df["Date & Time"] = pd.NaT
    return df


def summary(df):
    counts = df["Status"].value_counts()
    accepted = int(counts.get("Accepted", 0))
    rejected = int(counts.get("Rejected", 0))
    review = int(counts.get("Review Required", 0))
    assessed = accepted + rejected
    return {
        "total": len(df), "accepted": accepted, "rejected": rejected, "review": review,
        "accept_rate": accepted / assessed * 100 if assessed else 0,
        "defect_rate": rejected / assessed * 100 if assessed else 0,
    }


def summary_cards(df):
    s = summary(df)
    cards([
        ("Total inspections", f"{s['total']:,}", f"{s['review']:,} awaiting review", BLUE),
        ("Accepted", f"{s['accepted']:,}", f"{s['accept_rate']:.0f}% of assessed", STATUS_COLORS["Accepted"]),
        ("Rejected", f"{s['rejected']:,}", f"{s['defect_rate']:.0f}% of assessed", STATUS_COLORS["Rejected"]),
        ("Review required", f"{s['review']:,}", "Not counted in the defect rate", STATUS_COLORS["Review Required"]),
    ])


# ---------- per-component findings ----------

def explain(item):
    """One detected component as a flat dict, for both new and older saved records."""
    name = str(item.get("Component", "Unknown"))
    if name.lower() == "gear":
        raw, score = item.get("Gear Defect Finding"), item.get("Gear Defect Score")
        flagged, clear = raw == "Potential defect", raw == "No defect detected by model"
        classes = [config.GEAR_DEFECT_TYPES.get(str(c).lower(), str(c).capitalize())
                   for c in item.get("Gear Defect Classes") or []]
        kind = item.get("Defect Type") or ", ".join(sorted(set(classes)))
    else:
        raw, score = item.get("Anomaly Finding"), item.get("Anomaly Score")
        flagged, clear = raw == "Potential anomaly", raw == "No anomaly signal"
        kind = item.get("Defect Type") or ""

    limit = item.get("Anomaly Limit")
    ratio = float(score) / float(limit) if score is not None and limit and name.lower() != "gear" else None
    return {
        "Component": name,
        "Confidence": item.get("Confidence"),
        "Finding": "Defect" if flagged else "Clear" if clear else "Not screened",
        "Defect Type": kind if flagged else "",
        "Score": score,
        "Ratio": ratio,
        "Reason": item.get("Reason") or ("" if flagged or clear else "Not screened"),
    }


def analysis_table(items):
    """Table for one inspection. Only the components that were detected appear."""
    rows = [explain(i) for i in items]
    table = pd.DataFrame(rows, columns=["Component", "Confidence", "Finding", "Defect Type", "Score", "Reason"])
    table["Confidence"] = table["Confidence"].map(lambda v: f"{float(v):.0%}" if pd.notna(v) else "")
    table["Score"] = table["Score"].map(lambda v: f"{float(v):.3f}" if pd.notna(v) else "")
    return table


COMPONENT_COLUMNS = ["Inspection ID", "Status", "Component", "Confidence", "Finding",
                     "Defect Type", "Score", "Ratio", "Reason"]


def component_rows(df):
    """One row per detected component across all inspections (from saved details)."""
    import json
    rows = []
    for _, rec in df.iterrows():
        raw = rec.get("Detection Details")
        try:
            details = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            continue
        if not isinstance(details, dict):
            continue
        for item in details.get("Components", []):
            rows.append({"Inspection ID": rec.get("Inspection ID", ""), "Status": rec["Status"], **explain(item)})
    return pd.DataFrame(rows, columns=COMPONENT_COLUMNS)


# ---------- charts ----------

def chart_style(chart):
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(domain=False, gridColor="#e8edf3", labelColor="#4a5a6a", titleColor="#4a5a6a", labelFontSize=12)
        .configure_legend(orient="bottom", title=None, labelFontSize=12)
    )


def show(chart):
    st.altair_chart(chart_style(chart))


def _count_axis(title):
    return alt.X("Count:Q", title=title, axis=alt.Axis(tickMinStep=1, format="d"))


def bars(data, label, color, x_title="Count"):
    """Horizontal single-colour bar chart with the value printed at the end of each bar."""
    base = alt.Chart(data).encode(y=alt.Y(f"{label}:N", sort="-x", title=None), x=_count_axis(x_title))
    chart = base.mark_bar(color=color, cornerRadiusEnd=4, size=22) + base.mark_text(
        align="left", dx=6, color=NAVY, fontWeight="bold").encode(text="Count:Q")
    show(chart.properties(height=max(110, 44 * len(data)), width="container"))


def donut(df):
    data = (df["Status"].value_counts().reindex(list(STATUS_COLORS), fill_value=0)
            .rename_axis("Status").reset_index(name="Count"))
    data = data[data["Count"] > 0]
    ring = alt.Chart(data).mark_arc(innerRadius=70, outerRadius=108, cornerRadius=3).encode(
        theta="Count:Q", color=alt.Color("Status:N", scale=STATUS_SCALE), tooltip=["Status", "Count"])
    total = alt.Chart(pd.DataFrame({"t": [f"{len(df):,}"]})).mark_text(
        size=30, fontWeight="bold", color=NAVY).encode(text="t:N")
    show((ring + total).properties(width=250, height=250))


def daily_outcomes(df):
    dated = df.dropna(subset=["Date & Time"])
    if dated.empty:
        st.info("No valid inspection dates to plot yet.")
        return
    dated = dated.assign(Day=dated["Date & Time"].dt.normalize())
    days = sorted(dated["Day"].unique())[-14:]
    dated = dated[dated["Day"].isin(days)]
    labels = [pd.Timestamp(d).strftime("%d %b") for d in days]
    data = (dated.assign(Label=dated["Day"].dt.strftime("%d %b")).groupby(["Label", "Status"])
            .size().reset_index(name="Count"))
    chart = alt.Chart(data).mark_bar(size=34, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Label:O", sort=labels, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Count:Q", title="Inspections", axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("Status:N", scale=STATUS_SCALE),
        tooltip=["Label", "Status", "Count"])
    show(chart.properties(height=260, width="container"))


def defect_rate_trend(df):
    assessed = df[df["Status"] != "Review Required"].dropna(subset=["Date & Time"])
    daily = assessed.assign(Day=assessed["Date & Time"].dt.normalize()).groupby("Day")["Status"]
    if daily.ngroups < 2:
        st.info("The defect rate trend appears once inspections span at least two days.")
        return
    data = pd.DataFrame({"Assessed": daily.size(),
                         "Rate": daily.apply(lambda s: (s == "Rejected").mean() * 100)}).reset_index()
    data["Label"] = data["Day"].dt.strftime("%d %b")
    labels = list(data["Label"])
    base = alt.Chart(data).encode(
        x=alt.X("Label:O", sort=labels, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Rate:Q", title="Defect rate (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=["Label", alt.Tooltip("Rate:Q", format=".1f"), "Assessed"])
    show((base.mark_line(color=STATUS_COLORS["Rejected"], strokeWidth=3)
          + base.mark_point(color=STATUS_COLORS["Rejected"], filled=True, size=80)).properties(height=260, width="container"))


def by_component(df, share=False):
    parts = df.assign(Component=df["Part Type"].str.split(r",\s*", regex=True)).explode("Component").reset_index(drop=True)
    data = parts.groupby(["Component", "Status"]).size().reset_index(name="Count")
    x = alt.X("Count:Q", title="Share of inspections" if share else "Inspections",
              stack="normalize" if share else True,
              axis=alt.Axis(format="%") if share else alt.Axis(tickMinStep=1, format="d"))
    chart = alt.Chart(data).mark_bar(size=24).encode(
        y=alt.Y("Component:N", sort="-x", title=None), x=x,
        color=alt.Color("Status:N", scale=STATUS_SCALE), tooltip=["Component", "Status", "Count"])
    show(chart.properties(height=max(120, 46 * data["Component"].nunique()), width="container"))


def defect_counts(parts, column):
    """Bar chart of confirmed defect findings grouped by `column` (Defect Type or Component)."""
    found = parts[parts["Finding"] == "Defect"].copy()
    if found.empty:
        st.success("No defects have been recorded.")
        return
    if column == "Defect Type":
        found["Defect Type"] = found["Defect Type"].str.split(r",\s*", regex=True)
        found = found.explode("Defect Type")
    data = found[column].replace("", "Unclassified").value_counts().rename_axis(column).reset_index(name="Count")
    bars(data, column, STATUS_COLORS["Rejected"])


def score_distribution(parts):
    data = parts.dropna(subset=["Ratio"]).copy()
    if data.empty:
        st.info("Anomaly scores will appear here once nuts, bolts or bearings have been inspected.")
        return
    data["Flagged"] = data["Ratio"].map(lambda r: "Above limit" if r >= 1 else "Within limit")
    bars_ = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("Ratio:Q", bin=alt.Bin(step=0.2), title="Anomaly score as a multiple of the limit"),
        y=alt.Y("count()", title="Parts", axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("Flagged:N", scale=alt.Scale(domain=["Within limit", "Above limit"],
                        range=[STATUS_COLORS["Accepted"], STATUS_COLORS["Rejected"]])))
    limit = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=NAVY, strokeDash=[5, 4], size=2).encode(x="x:Q")
    show((bars_ + limit).properties(height=260, width="container"))


def confidence_by_component(parts):
    data = parts.assign(Confidence=pd.to_numeric(parts["Confidence"], errors="coerce")).dropna(subset=["Confidence"])
    if data.empty:
        st.info("No detection confidence values recorded yet.")
        return
    data = data.groupby("Component")["Confidence"].mean().reset_index()
    base = alt.Chart(data).encode(
        y=alt.Y("Component:N", sort="-x", title=None),
        x=alt.X("Confidence:Q", title="Average detection confidence", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")))
    chart = base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=22) + base.mark_text(
        align="left", dx=6, color=NAVY, fontWeight="bold").encode(text=alt.Text("Confidence:Q", format=".0%"))
    show(chart.properties(height=max(110, 44 * len(data)), width="container"))
