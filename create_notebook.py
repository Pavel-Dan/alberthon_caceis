"""
Generator: creates CACEIS_Human_Capital_Analysis.ipynb
Run with: py create_notebook.py
"""
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"}
}

cells = []
md   = new_markdown_cell
code = new_code_cell

# ─────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────
cells.append(md("""\
# CACEIS — Human Capital Valuation
## Deliverable 2 · Data Pipeline & Exploratory Analysis

**Bronze → Silver → Gold pipeline** (DuckDB as local data warehouse)

| Folder | Content | Status |
|--------|---------|--------|
| HR Data | Headcount, turnover, compensation, performance, absenteeism | ✅ Part 1 |
| Training | Plans, completion rates, satisfaction scores | 🔜 Part 2 |
| Finance | HC-ROI, PNB/FTE, GOI/FTE | 🔜 Part 3 |
| Governance | Diversity, CSR programs | 🔜 Part 4 |
| Employee Satisfaction | Survey scores 2021–2025 | 🔜 Part 5 |
"""))

# ─────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────
cells.append(code("""\
import sys, os, warnings
warnings.filterwarnings("ignore")

import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE_DIR = "c:/Users/pavel/Downloads/CACEIS Alberthon/caceis-data-provided/Sujet Alberthon"
HR_DIR   = BASE_DIR + "/HR Data"
DB_PATH  = BASE_DIR + "/caceis_pipeline.duckdb"

con = duckdb.connect(DB_PATH)
print(f"DuckDB {duckdb.__version__} connected")
print(f"Database: {DB_PATH}")

# Brand colours
TEAL   = "#00897B"
BLUE   = "#1565C0"
ORANGE = "#E65100"
RED    = "#B71C1C"
PINK   = "#AD1457"
PURPLE = "#4A148C"
SEQ    = [TEAL, BLUE, ORANGE, RED, PINK, PURPLE]
"""))

# ─────────────────────────────────────────────
# PART 1 – HR DATA PIPELINE
# ─────────────────────────────────────────────
cells.append(md("""\
---
## Part 1 — HR Data
### Pipeline: Bronze ingestion → Silver cleaning → DuckDB Gold tables

Source files (HR Data folder):
- `Data.xlsx` — Sheet1 (headcount snapshots Jan 2023–Dec 2025), Turnover FR, Compensation FR/LU
- `20240222 - CACEIS Notes evaluation 2023.xlsx` — Performance grades 2023
- `20250218 - Stats CACEIS EAE EP … cloture.xlsx` — Annual reviews 2024
- `2025 - Stats CACEIS EAE EP … Vretraitement.xlsx` — Annual reviews 2025
- `20260121 - Absentéisme … 2025.xlsx` — Absence detail 2025
"""))

cells.append(code("""\
# ── INGEST: HR Data ────────────────────────────────────────────────────────
print("Loading HR Data…")

# ── Table 1: hr_headcount ──────────────────────────────────────────────────
hc = pd.read_excel(HR_DIR + "/Data.xlsx", sheet_name="Sheet1")
hc.columns = [c.strip() for c in hc.columns]
hc = hc.rename(columns={
    "PERIOD":                    "period",
    "COUNTRY_GROUP":             "country",
    "COUNTRY_GROUP_LABEL_EN":    "country_name",
    "SEXE_GROUP_LABEL_EN":       "gender",
    "CONTRACT_GROUP_LABEL_EN":   "contract",
    "Age range":                 "age_range",
    "DEGREE_LEVEL_GROUP_LABEL_EN":"education",
    "REASON_ENTRY_GROUP_LABEL_EN":"entry_reason",
    "DATE_ENTRY_CACEIS":         "date_entry_caceis",
})
hc["period"] = pd.to_datetime(hc["period"])
hc["year"]   = hc["period"].dt.year
hc["month"]  = hc["period"].dt.month
hc = hc[["period","year","month","country","country_name","gender",
          "contract","age_range","education","entry_reason","date_entry_caceis"]]

con.execute("DROP TABLE IF EXISTS hr_headcount")
con.execute("CREATE TABLE hr_headcount AS SELECT * FROM hc")
print(f"  hr_headcount:        {len(hc):>8,} rows")

# ── Table 2: hr_turnover_fr ────────────────────────────────────────────────
raw_to = pd.read_excel(HR_DIR + "/Data.xlsx", sheet_name="taux mob_TO FR", header=None)
# Header is row index 4; data rows start at 5
to_df = raw_to.iloc[5:, [0,1,2,3,4,5,6,7]].copy()
to_df.columns = ["period","effectif_moyen_cdi","mob_groupe","mob_interne",
                 "taux_mob_externe","taux_mob_interne","taux_mobilite","taux_turnover"]
to_df = to_df.dropna(subset=["period"])
to_df["period"] = pd.to_datetime(to_df["period"], errors="coerce")
to_df = to_df.dropna(subset=["period"])
for col in to_df.columns[1:]:
    to_df[col] = pd.to_numeric(to_df[col], errors="coerce")
to_df["year"]  = to_df["period"].dt.year
to_df["month"] = to_df["period"].dt.month

con.execute("DROP TABLE IF EXISTS hr_turnover_fr")
con.execute("CREATE TABLE hr_turnover_fr AS SELECT * FROM to_df")
print(f"  hr_turnover_fr:      {len(to_df):>8,} rows  ({to_df['year'].min()}–{to_df['year'].max()})")

# ── Table 3: hr_compensation_fr ────────────────────────────────────────────
raw_comp = pd.read_excel(HR_DIR + "/Data.xlsx", sheet_name="Compensation Data FR", header=None)

def _parse_comp(df, col_start, period_label):
    rows = []
    for i in range(4, len(df)):
        role  = df.iloc[i, col_start]
        count = df.iloc[i, col_start + 1]
        fixed = df.iloc[i, col_start + 2]
        var   = df.iloc[i, col_start + 3]
        if (pd.notna(role) and str(role).strip() not in ["nan","Total général"]
                and pd.notna(count)):
            rows.append({"period": period_label, "role": str(role).strip(),
                         "headcount": count, "avg_fixed_salary": fixed,
                         "avg_variable": var})
    return rows

comp = pd.DataFrame(
    _parse_comp(raw_comp, 0,  "Mars 2023") +
    _parse_comp(raw_comp, 6,  "Mars 2024") +
    _parse_comp(raw_comp, 12, "Mars 2025")
)
for col in ["headcount","avg_fixed_salary","avg_variable"]:
    comp[col] = pd.to_numeric(comp[col], errors="coerce")
comp = comp.dropna(subset=["headcount","avg_fixed_salary"])
comp["year"] = comp["period"].str.extract(r"(\\d{4})").astype(int)

con.execute("DROP TABLE IF EXISTS hr_compensation_fr")
con.execute("CREATE TABLE hr_compensation_fr AS SELECT * FROM comp")
print(f"  hr_compensation_fr:  {len(comp):>8,} rows")

# ── Table 4: hr_performance_2023 ──────────────────────────────────────────
perf = pd.read_excel(HR_DIR + "/20240222 - CACEIS Notes evaluation 2023.xlsx", sheet_name="Feuil1")
perf.columns = [c.strip().lower() for c in perf.columns]
perf = perf.rename(columns={"pays":"pays","contrat":"contrat","note":"note"})
con.execute("DROP TABLE IF EXISTS hr_performance_2023")
con.execute("CREATE TABLE hr_performance_2023 AS SELECT * FROM perf")
print(f"  hr_performance_2023: {len(perf):>8,} rows")

# ── Tables 5 & 6: hr_eae_2024, hr_eae_2025 ────────────────────────────────
eae24 = pd.read_excel(HR_DIR + "/20250218 - Stats CACEIS EAE EP 18-02-2025 Version Définitive cloture.xlsx",
                      sheet_name="Database")
eae24.columns = [c.strip() for c in eae24.columns]
con.execute("DROP TABLE IF EXISTS hr_eae_2024")
con.execute("CREATE TABLE hr_eae_2024 AS SELECT * FROM eae24")
print(f"  hr_eae_2024:         {len(eae24):>8,} rows")

eae25 = pd.read_excel(HR_DIR + "/2025 - Stats CACEIS EAE EP fichier de travail - Vretraitement.xlsx",
                      sheet_name="Database")
eae25.columns = [c.strip() for c in eae25.columns]
con.execute("DROP TABLE IF EXISTS hr_eae_2025")
con.execute("CREATE TABLE hr_eae_2025 AS SELECT * FROM eae25")
print(f"  hr_eae_2025:         {len(eae25):>8,} rows")

# ── Table 7: hr_absenteeism_2025 ──────────────────────────────────────────
abs25 = pd.read_excel(HR_DIR + "/20260121 - Absentéisme_-_détail_affectation_-_Bilan_social 2025.xlsx",
                      sheet_name="extract")
abs25.columns = [c.strip() for c in abs25.columns]
abs25["Date Absence"] = pd.to_datetime(abs25["Date Absence"], errors="coerce")
abs25["year"]  = abs25["Date Absence"].dt.year
abs25["month"] = abs25["Date Absence"].dt.month
con.execute("DROP TABLE IF EXISTS hr_absenteeism_2025")
con.execute("CREATE TABLE hr_absenteeism_2025 AS SELECT * FROM abs25")
print(f"  hr_absenteeism_2025: {len(abs25):>8,} rows")

print("\\n✓ HR pipeline complete — tables loaded into DuckDB")
"""))

# ─────────────────────────────────────────────
# 1.1 HEADCOUNT EVOLUTION
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.1 Workforce Headcount Evolution (2023–2025)
Monthly snapshots of total active employees across all 18 countries.
"""))

cells.append(code("""\
monthly = con.execute(\"\"\"
    SELECT
        period,
        year,
        COUNT(*)                                              AS headcount,
        COUNT(CASE WHEN gender = 'Female' THEN 1 END)        AS female,
        COUNT(CASE WHEN gender = 'Male'   THEN 1 END)        AS male,
        COUNT(CASE WHEN contract = 'Permanent contract' THEN 1 END) AS permanent,
        ROUND(COUNT(CASE WHEN gender = 'Female' THEN 1 END) * 100.0 / COUNT(*), 1) AS pct_female
    FROM hr_headcount
    GROUP BY period, year
    ORDER BY period
\"\"\").df()

fig = px.line(
    monthly, x="period", y="headcount",
    color_discrete_sequence=[TEAL],
    title="<b>Monthly Headcount Evolution — CACEIS Group (2023–2025)</b>",
    labels={"headcount": "Employees", "period": ""},
    markers=True
)
fig.update_traces(line_width=2.5)
fig.update_layout(
    xaxis=dict(showgrid=False),
    yaxis=dict(gridcolor="#eee"),
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial",
    hovermode="x unified"
)
fig.show()

# Summary stats
latest  = monthly.iloc[-1]
first   = monthly.iloc[0]
growth  = (latest["headcount"] - first["headcount"]) / first["headcount"] * 100
print(f"Headcount Jan-2023: {int(first['headcount']):,}  →  "
      f"Latest ({latest['period'].strftime('%b-%Y')}): {int(latest['headcount']):,}  "
      f"({growth:+.1f}%)")
"""))

# ─────────────────────────────────────────────
# 1.2 COUNTRY + GENDER
# ─────────────────────────────────────────────
cells.append(md("### 1.2 Geography & Gender Distribution"))

cells.append(code("""\
# ── Country distribution (latest period) ──────────────────────────────────
country_df = con.execute(\"\"\"
    SELECT country_name,
           COUNT(*) AS headcount,
           ROUND(COUNT(CASE WHEN gender='Female' THEN 1 END)*100.0/COUNT(*),1) AS pct_female
    FROM hr_headcount
    WHERE period = (SELECT MAX(period) FROM hr_headcount)
    GROUP BY country_name
    ORDER BY headcount DESC
\"\"\").df()

fig_c = px.bar(
    country_df, x="headcount", y="country_name", orientation="h",
    color="pct_female", color_continuous_scale="Teal",
    color_continuous_midpoint=50,
    title="<b>Headcount by Country — Latest Period</b><br>"
          "<sup>Colour = % female (50 = parity)</sup>",
    labels={"headcount": "Employees", "country_name": "", "pct_female": "% Female"},
    text="headcount"
)
fig_c.update_layout(
    yaxis=dict(autorange="reversed"),
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", coloraxis_showscale=True
)
fig_c.show()

# ── Gender trend ───────────────────────────────────────────────────────────
fig_g = go.Figure()
fig_g.add_trace(go.Scatter(
    x=monthly["period"], y=monthly["pct_female"],
    name="% Female", line=dict(color=PINK, width=2.5),
    fill="tozeroy", fillcolor="rgba(173,20,87,0.08)"
))
fig_g.add_hline(y=50, line_dash="dash", line_color="#aaa",
                annotation_text="Parity 50%", annotation_position="top right")
fig_g.update_layout(
    title="<b>Female Representation Over Time (%)</b>",
    xaxis_title="", yaxis_title="% Female",
    yaxis_range=[40, 60],
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", showlegend=False
)
fig_g.show()
"""))

# ─────────────────────────────────────────────
# 1.3 AGE DISTRIBUTION
# ─────────────────────────────────────────────
cells.append(md("### 1.3 Age Distribution by Gender (Dec 2024 snapshot)"))

cells.append(code("""\
age_df = con.execute(\"\"\"
    SELECT age_range, gender, COUNT(*) AS count
    FROM hr_headcount
    WHERE year = 2024 AND month = 12
    GROUP BY age_range, gender
    ORDER BY age_range
\"\"\").df()

# Clean label: TRANCHE_40-49 → 40-49
age_df["age_label"] = age_df["age_range"].str.replace("TRANCHE_","")

fig = px.bar(
    age_df, x="count", y="age_label", color="gender", orientation="h",
    color_discrete_map={"Female": PINK, "Male": BLUE},
    barmode="group",
    title="<b>Age Distribution by Gender — Dec 2024</b>",
    labels={"count": "Employees", "age_label": "Age Range", "gender": ""},
    category_orders={"age_label": ["20-29","30-39","40-49","50-59","60-69"]}
)
fig.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", legend=dict(orientation="h", y=1.05)
)
fig.show()
"""))

# ─────────────────────────────────────────────
# 1.4 TURNOVER
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.4 Turnover Analysis — France (CDI)
Rates are **cumulative YTD**, resetting each January. The annual rate = December value.
"""))

cells.append(code("""\
turnover = con.execute(\"\"\"
    SELECT * FROM hr_turnover_fr ORDER BY period
\"\"\").df()

# Annual (December) rates
annual_to = turnover[turnover["month"] == 12][["year","taux_turnover"]].copy()
annual_to["pct"] = (annual_to["taux_turnover"] * 100).round(1)

fig_bar = px.bar(
    annual_to, x="year", y="pct",
    text="pct", color_discrete_sequence=[TEAL],
    title="<b>Annual Turnover Rate — France CDI (%)</b>",
    labels={"pct": "Turnover %", "year": ""}
)
fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_bar.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis_range=[0, 25], font_family="Arial",
    xaxis=dict(tickvals=annual_to["year"].tolist(), type="category")
)
fig_bar.show()

# Monthly cumulative trend coloured by year
fig_line = px.line(
    turnover, x="month", y=turnover["taux_turnover"]*100,
    color="year", color_discrete_sequence=SEQ,
    title="<b>Cumulative YTD Turnover by Month — France CDI (%)</b>",
    labels={"y": "Cumulative Turnover %", "month": "Month"},
    markers=True
)
fig_line.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", hovermode="x unified"
)
fig_line.show()

print("Insight: Turnover dropped sharply from 20.1% (2023) to 6.4% (2024).")
print("The 2023 spike likely reflects post-merger restructuring exits.")
"""))

# ─────────────────────────────────────────────
# 1.5 COMPENSATION
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.5 Compensation Analysis — France
Salary data at role level for March 2023, March 2024, March 2025.
"""))

cells.append(code("""\
# ── Weighted average by year ───────────────────────────────────────────────
comp_summary = con.execute(\"\"\"
    SELECT year, period,
        SUM(headcount)                                              AS total_headcount,
        ROUND(SUM(headcount * avg_fixed_salary) / SUM(headcount))  AS wtd_avg_fixed,
        ROUND(SUM(headcount * avg_variable)     / SUM(headcount))  AS wtd_avg_variable,
        ROUND(SUM(headcount * (avg_fixed_salary + avg_variable)) / SUM(headcount)) AS wtd_avg_total
    FROM hr_compensation_fr
    WHERE headcount IS NOT NULL AND avg_fixed_salary IS NOT NULL
    GROUP BY year, period
    ORDER BY year
\"\"\").df()

fig_comp = go.Figure()
fig_comp.add_bar(
    name="Fixed Salary", x=comp_summary["period"],
    y=comp_summary["wtd_avg_fixed"], marker_color=TEAL,
    text=comp_summary["wtd_avg_fixed"].map("{:,.0f} €".format),
    textposition="inside"
)
fig_comp.add_bar(
    name="Variable Bonus", x=comp_summary["period"],
    y=comp_summary["wtd_avg_variable"], marker_color=ORANGE,
    text=comp_summary["wtd_avg_variable"].map("{:,.0f} €".format),
    textposition="inside"
)
fig_comp.update_layout(
    barmode="stack",
    title="<b>Weighted-Average Compensation per Employee — France</b><br>"
          "<sup>Fixed + Variable, March snapshot</sup>",
    yaxis_title="€ / employee", xaxis_title="",
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial",
    legend=dict(orientation="h", y=1.05)
)
fig_comp.show()

# ── Top 20 roles by avg fixed salary (Mars 2025) ──────────────────────────
top_roles = con.execute(\"\"\"
    SELECT role, headcount, avg_fixed_salary, avg_variable,
           avg_fixed_salary + avg_variable AS total_comp
    FROM hr_compensation_fr
    WHERE year = 2025 AND headcount >= 2
    ORDER BY avg_fixed_salary DESC
    LIMIT 20
\"\"\").df()

fig_roles = px.bar(
    top_roles, x="avg_fixed_salary", y="role", orientation="h",
    color="total_comp", color_continuous_scale="Teal",
    hover_data=["headcount","avg_variable"],
    title="<b>Top 20 Roles by Fixed Salary — France (Mars 2025)</b>",
    labels={"avg_fixed_salary": "Avg Fixed Salary (€)", "role": "",
            "total_comp": "Total Comp (€)"}
)
fig_roles.update_layout(
    yaxis=dict(autorange="reversed"),
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial"
)
fig_roles.show()

print(comp_summary[["period","total_headcount","wtd_avg_fixed","wtd_avg_variable","wtd_avg_total"]].to_string(index=False))
"""))

# ─────────────────────────────────────────────
# 1.6 PERFORMANCE
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.6 Performance Reviews
- **2023**: Numerical grade (1–5) for France + Luxembourg
- **2024–2025**: Manager evaluation text labels (EAE/EP)
"""))

cells.append(code("""\
# ── Performance grades 2023 ────────────────────────────────────────────────
perf_dist = con.execute(\"\"\"
    SELECT note,
           COUNT(*) AS count,
           ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) AS pct
    FROM hr_performance_2023
    WHERE note IS NOT NULL AND note > 0
    GROUP BY note
    ORDER BY note
\"\"\").df()

label_map = {1: "1 – Insufficient", 2: "2 – To develop",
             3: "3 – Meets expectations", 4: "4 – Above expectations",
             5: "5 – Exceptional"}
perf_dist["label"] = perf_dist["note"].map(label_map)
colours_perf = [RED, ORANGE, TEAL, BLUE, PURPLE]

fig_p = px.bar(
    perf_dist, x="label", y="pct",
    text="pct", color="label",
    color_discrete_sequence=colours_perf,
    title="<b>Performance Grade Distribution 2023</b><br>"
          "<sup>France + Luxembourg (CDI/CDD, n=2,544)</sup>",
    labels={"pct": "%", "label": ""}
)
fig_p.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_p.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", showlegend=False, yaxis_range=[0, 65]
)
fig_p.show()

# ── EAE manager evaluation 2024 vs 2025 ───────────────────────────────────
eval_map_24 = {
    "1 - Insuffisante": 1, "2 - A développer": 2,
    "3 - A la hauteur des attentes": 3,
    "4 - Supérieure aux attentes": 4, "5 - Exceptionnelle": 5
}
eval_map_25 = {
    "1 - Insufficient": 1, "2 - To be developed": 2,
    "3 - Meets expectations": 3,
    "4 - Above expectations": 4, "5 - Exceptional": 5
}
short_labels = {1: "1·Insuff.", 2: "2·Develop", 3: "3·Meets",
                4: "4·Above", 5: "5·Excep."}

def _eae_dist(df, col, mapping):
    s = df[col].dropna().map(mapping).value_counts().sort_index()
    res = pd.DataFrame({"score": s.index, "count": s.values})
    res["pct"] = (res["count"] / res["count"].sum() * 100).round(1)
    res["label"] = res["score"].map(short_labels)
    return res

ev24 = _eae_dist(eae24, "Evaluation manager", eval_map_24)
ev24["year"] = "2024"
ev25 = _eae_dist(eae25, "Evaluation manager", eval_map_25)
ev25["year"] = "2025"
ev = pd.concat([ev24, ev25])

fig_ev = px.bar(
    ev, x="label", y="pct", color="year", barmode="group",
    text="pct",
    color_discrete_map={"2024": TEAL, "2025": BLUE},
    title="<b>Manager Evaluation Distribution — 2024 vs 2025</b>",
    labels={"pct": "%", "label": "", "year": "Year"},
    category_orders={"label": ["1·Insuff.","2·Develop","3·Meets","4·Above","5·Excep."]}
)
fig_ev.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_ev.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", yaxis_range=[0, 65],
    legend=dict(orientation="h", y=1.05)
)
fig_ev.show()

# Review completion rates
def _completion(df, col_status):
    total    = len(df)
    done     = (df[col_status] == "Entretien(s) terminé(s)").sum()
    return round(done / total * 100, 1)

r24 = _completion(eae24, "Statut du document")
r25 = _completion(eae25, "Statut du document")
print(f"Review completion rate:  2024 = {r24}%  |  2025 = {r25}%")
print(f"Employees reviewed:      2024 = {len(eae24):,}  |  2025 = {len(eae25):,}")
"""))

# ─────────────────────────────────────────────
# 1.7 ABSENTEEISM
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.7 Absenteeism Analysis — France 2025
Individual absence-day records (127,825 rows). Key metric: **Jours Ouvrés Absence** (working days absent).
"""))

cells.append(code("""\
# ── Absence by reason category ─────────────────────────────────────────────
reason_df = con.execute(\"\"\"
    SELECT "Regroupement Jour Absences" AS reason,
           ROUND(SUM("Jours Ouvrés Absence"), 0) AS total_days,
           COUNT(DISTINCT "Employee Code")        AS nb_employees
    FROM hr_absenteeism_2025
    WHERE "Regroupement Jour Absences" IS NOT NULL
      AND "Jours Ouvrés Absence" > 0
    GROUP BY reason
    ORDER BY total_days DESC
    LIMIT 15
\"\"\").df()

fig_r = px.bar(
    reason_df, x="total_days", y="reason", orientation="h",
    color="total_days", color_continuous_scale="Teal",
    title="<b>Absence Days by Category — France 2025</b><br>"
          "<sup>Top 15 reasons by total working days lost</sup>",
    labels={"total_days": "Total Working Days", "reason": ""},
    text="total_days"
)
fig_r.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
fig_r.update_layout(
    yaxis=dict(autorange="reversed"),
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", coloraxis_showscale=False,
    xaxis=dict(showgrid=True, gridcolor="#eee")
)
fig_r.show()

# ── Monthly seasonality ────────────────────────────────────────────────────
monthly_abs = con.execute(\"\"\"
    SELECT month,
           ROUND(SUM("Jours Ouvrés Absence"), 0)   AS total_days,
           COUNT(DISTINCT "Employee Code")          AS employees_absent
    FROM hr_absenteeism_2025
    WHERE "Jours Ouvrés Absence" > 0
    GROUP BY month
    ORDER BY month
\"\"\").df()
monthly_abs["month_label"] = monthly_abs["month"].map(
    {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
     7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
)

fig_m = px.bar(
    monthly_abs, x="month_label", y="total_days",
    color_discrete_sequence=[TEAL],
    title="<b>Monthly Absence Days — France 2025</b>",
    labels={"total_days": "Working Days Lost", "month_label": ""},
    text="total_days"
)
fig_m.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
fig_m.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", xaxis=dict(showgrid=False)
)
fig_m.show()

# ── Gender breakdown ───────────────────────────────────────────────────────
gender_abs = con.execute(\"\"\"
    SELECT "Genre" AS gender,
           ROUND(SUM("Jours Ouvrés Absence"), 0) AS total_days
    FROM hr_absenteeism_2025
    WHERE "Jours Ouvrés Absence" > 0
      AND "Genre" IS NOT NULL
    GROUP BY gender
\"\"\").df()
print(gender_abs.to_string(index=False))
total_abs = gender_abs["total_days"].sum()
print(f"\\nTotal absence days 2025: {total_abs:,.0f}")
"""))

# ─────────────────────────────────────────────
# 1.8 HR KPIs SUMMARY
# ─────────────────────────────────────────────
cells.append(md("""\
### 1.8 HR KPIs — Computed Values

Summary of KPIs derived from HR data. Finance, Training and Survey KPIs will be added in Parts 2–5.
"""))

cells.append(code("""\
# ── Compute KPIs from HR data ──────────────────────────────────────────────

# KPI-6a: % Female (global, latest period)
pct_female = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN gender='Female' THEN 1 END) * 100.0 / COUNT(*), 1)
    FROM hr_headcount
    WHERE period = (SELECT MAX(period) FROM hr_headcount)
\"\"\").fetchone()[0]

# KPI-6b: % Female (France only, Dec 2024)
pct_female_fr = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN gender='Female' THEN 1 END) * 100.0 / COUNT(*), 1)
    FROM hr_headcount
    WHERE country = 'FR' AND year = 2024 AND month = 12
\"\"\").fetchone()[0]

# Turnover rates (re-query from DuckDB)
_turnover = con.execute("SELECT * FROM hr_turnover_fr ORDER BY period").df()
to_2023 = round(_turnover[(_turnover.year==2023)&(_turnover.month==12)]["taux_turnover"].values[0]*100, 1)
to_2024 = round(_turnover[(_turnover.year==2024)&(_turnover.month==12)]["taux_turnover"].values[0]*100, 1)
to_2025 = round(_turnover[(_turnover.year==2025)&(_turnover.month==12)]["taux_turnover"].values[0]*100, 1)

# Performance excellence rate 2023 (note >= 4)
excellence_rate = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN note >= 4 THEN 1 END) * 100.0 / COUNT(*), 1)
    FROM hr_performance_2023
    WHERE note > 0
\"\"\").fetchone()[0]

# Review completion rate 2024 / 2025
rev_comp_24 = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN "Statut du document"='Entretien(s) terminé(s)' THEN 1 END)*100.0/COUNT(*),1)
    FROM hr_eae_2024
\"\"\").fetchone()[0]
rev_comp_25 = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN "Statut du document"='Entretien(s) terminé(s)' THEN 1 END)*100.0/COUNT(*),1)
    FROM hr_eae_2025
\"\"\").fetchone()[0]

# Total headcount (latest)
headcount_latest = int(con.execute(\"\"\"
    SELECT COUNT(*) FROM hr_headcount
    WHERE period = (SELECT MAX(period) FROM hr_headcount)
\"\"\").fetchone()[0])

kpis = [
    ("KPI-6", "Gender Representation Index",
     f"{pct_female}% women (global) | {pct_female_fr}% women (France)"),
    ("KPI-7", "Annual Turnover Rate — France CDI",
     f"2023: {to_2023}%  →  2024: {to_2024}%  →  2025: {to_2025}%"),
    ("—",     "Performance Excellence Rate 2023",
     f"{excellence_rate}% employees rated ≥ 4/5"),
    ("—",     "Annual Review Completion Rate",
     f"2024: {rev_comp_24}%  |  2025: {rev_comp_25}%"),
    ("—",     "Total Headcount (latest period)",
     f"{headcount_latest:,} employees"),
]

kpi_df = pd.DataFrame(kpis, columns=["KPI", "Name", "Value"])
print("=" * 72)
print(f"{'KPI':<8} {'Name':<40} {'Value'}")
print("=" * 72)
for _, row in kpi_df.iterrows():
    print(f"{row['KPI']:<8} {row['Name']:<40} {row['Value']}")
print("=" * 72)
print("\\n→ KPIs 1-5 (HC-ROI, Revenue/FTE, Engagement, Training) added in Parts 2-5.")
"""))

# ═════════════════════════════════════════════
# PART 2 – TRAINING
# ═════════════════════════════════════════════
cells.append(md("""\
---
## Part 2 — Training
### Pipeline: Bronze ingestion → Silver cleaning → DuckDB Gold tables

Source files (Training folder):
- `Training_Records_Unnamed.xlsx` — 14,943 training sessions (2023–2025), hours, status, provider
- `Quick_Review_Unnamed.xlsx` — 9,706 immediate post-training satisfaction surveys (1–5 ratings)
- `Cold_Review_Unnamed.xlsx` — 8,647 delayed impact surveys (behavioral transfer, Oui/Non + 4-level)
"""))

cells.append(code("""\
# ── INGEST: Training Data ──────────────────────────────────────────────────
TRAIN_DIR = BASE_DIR + "/Training"
print("Loading Training data…")

# ── Table 1: training_records ──────────────────────────────────────────────
tr = pd.read_excel(TRAIN_DIR + "/Training_Records_Unnamed.xlsx", sheet_name="Final_CSV")
tr.columns = [c.strip() for c in tr.columns]
tr = tr.rename(columns={
    "Seesion_Start_Date":  "session_start",
    "Session_End_Date":    "session_end",
    "Session_ID":          "session_id",
    "Status":              "status",
    "Total_Training_Hours":"hours",
    "Year":                "year",
    "Attended_Courses":    "course",
    "Organization":        "provider",
    "Employee Code":       "employee_code",
    "Entity":              "entity",
    "Direction":           "direction",
    "Certifications":      "certification",
})
tr["session_start"] = pd.to_datetime(tr["session_start"], errors="coerce", dayfirst=True)
tr["session_end"]   = pd.to_datetime(tr["session_end"],   errors="coerce", dayfirst=True)
tr["hours"]         = pd.to_numeric(tr["hours"], errors="coerce")
con.execute("DROP TABLE IF EXISTS training_records")
con.execute("CREATE TABLE training_records AS SELECT * FROM tr")
print(f"  training_records:     {len(tr):>7,} rows")

# ── Table 2: training_quick_review ────────────────────────────────────────
qr = pd.read_excel(TRAIN_DIR + "/Quick_Review_Unnamed.xlsx", sheet_name="Data")
qr.columns = [c.strip() for c in qr.columns]
qr = qr.rename(columns={
    "Note générale":                "note_generale",
    "Qualité d'organisation":       "qualite_organisation",
    "Qualité d'animation":          "qualite_animation",
    "Qualité de contenu":           "qualite_contenu",
    "Mode de formation":            "mode",
    "Statut":                       "statut",
    "Organisme":                    "provider",
    "ID de session":                "session_id",
    "Formation":                    "course",
    "Formateur":                    "formateur",
    "Lieu de session":              "lieu",
    "Date de début de session":     "session_start",
    "Date de fin de session":       "session_end",
})
# Remaining Likert columns (cols 15-22) – short aliases
likert_map = {
    "La formation était adaptée à mes objectifs":
        "adapte_objectifs",
    "Le formateur maitrise parfaitement son sujet, les supports pédagogiques sont adaptés":
        "qualite_formateur",
    "Mon intérêt a été maintenu tout au long de la formation":
        "maintien_interet",
    "Les objectifs décrits en début de formation ont été atteints":
        "objectifs_atteints",
    "L'équilibre entre apport théorique et exercices pratiques était bon":
        "equilibre_th_pratique",
    "L'organisation pratique de la formation était bonne (accueil, locaux et/ou simplicité de connexion, logiciel...)":
        "organisation_pratique",
    "Je recommanderais cette formation à un collègue":
        "recommandation_collegue",
}
qr = qr.rename(columns=likert_map)
for col in ["note_generale","qualite_organisation","qualite_animation","qualite_contenu",
            "adapte_objectifs","qualite_formateur","maintien_interet","objectifs_atteints",
            "equilibre_th_pratique","organisation_pratique","recommandation_collegue"]:
    if col in qr.columns:
        qr[col] = pd.to_numeric(qr[col], errors="coerce")
qr["session_start"] = pd.to_datetime(qr["session_start"], errors="coerce", dayfirst=True)
qr["session_end"]   = pd.to_datetime(qr["session_end"],   errors="coerce", dayfirst=True)
con.execute("DROP TABLE IF EXISTS training_quick_review")
con.execute("CREATE TABLE training_quick_review AS SELECT * FROM qr")
print(f"  training_quick_review:{len(qr):>7,} rows")

# ── Table 3: training_cold_review ─────────────────────────────────────────
cr = pd.read_excel(TRAIN_DIR + "/Cold_Review_Unnamed.xlsx", sheet_name="Data")
cr.columns = [c.strip() for c in cr.columns]
# Short aliases for impact questions
impact_cols_map = {}
for col in cr.columns:
    c = col.strip()
    if "confiance" in c.lower():
        impact_cols_map[col] = "impact_confiance"
    elif "quotidien" in c.lower():
        impact_cols_map[col] = "impact_quotidien"
    elif "qualité" in c.lower() or "efficacité" in c.lower():
        impact_cols_map[col] = "impact_qualite_travail"
    elif "perfectionner" in c.lower():
        impact_cols_map[col] = "impact_perfectionnement"
    elif "nouvelles compétences" in c.lower():
        impact_cols_map[col] = "impact_nouvelles_competences"
    elif "répondu" in c.lower() or "attentes initiales" in c.lower():
        impact_cols_map[col] = "repondu_attentes"
    elif "adéquation" in c.lower():
        impact_cols_map[col] = "adequation_metier"
    elif "recommanderiez" in c.lower():
        impact_cols_map[col] = "recommandation"
    elif "connaissances acquises" in c.lower():
        impact_cols_map[col] = "utilisation_connaissances"
    elif "diplôme ou" in c.lower() and "préparation" in c.lower():
        impact_cols_map[col] = "visait_diplome"
    elif "obtenu le diplôme" in c.lower():
        impact_cols_map[col] = "obtenu_diplome"
cr = cr.rename(columns=impact_cols_map)
cr = cr.rename(columns={
    "Date":         "date",
    "Matricule":    "matricule",
    "Formation":    "course",
    "Organization": "provider",
    "Session_ID":   "session_id",
    "Status":       "status",
    "Date de début de session": "session_start",
    "Date de fin de session":   "session_end",
    "Lieu de session":          "lieu",
})
cr["date"]          = pd.to_datetime(cr["date"], errors="coerce", dayfirst=True)
cr["session_start"] = pd.to_datetime(cr["session_start"], errors="coerce", dayfirst=True)
cr["session_end"]   = pd.to_datetime(cr["session_end"],   errors="coerce", dayfirst=True)
con.execute("DROP TABLE IF EXISTS training_cold_review")
con.execute("CREATE TABLE training_cold_review AS SELECT * FROM cr")
print(f"  training_cold_review: {len(cr):>7,} rows")

print("\\n✓ Training pipeline complete")
"""))

# ─────────────────────────────────────────────
# 2.1 TRAINING VOLUME & COMPLETION
# ─────────────────────────────────────────────
cells.append(md("### 2.1 Training Volume & Completion Rate (2023–2025)"))

cells.append(code("""\
# ── Sessions & hours by year ───────────────────────────────────────────────
vol = con.execute(\"\"\"
    SELECT year,
        COUNT(*)                                                          AS sessions,
        COUNT(CASE WHEN status = 'Réalisé' THEN 1 END)                   AS completed,
        COUNT(CASE WHEN status = 'Annulée' THEN 1 END)                   AS cancelled,
        ROUND(SUM(CASE WHEN status = 'Réalisé' THEN hours ELSE 0 END))   AS total_hours,
        ROUND(AVG(CASE WHEN status = 'Réalisé' THEN hours END), 2)       AS avg_hours,
        ROUND(COUNT(CASE WHEN status='Réalisé' THEN 1 END)*100.0/COUNT(*), 1) AS completion_pct
    FROM training_records
    GROUP BY year
    ORDER BY year
\"\"\").df()

fig_vol = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Training Sessions by Status", "Total Hours & Avg Duration")
)
fig_vol.add_bar(
    row=1, col=1, x=vol["year"].astype(str), y=vol["completed"],
    name="Completed", marker_color=TEAL
)
fig_vol.add_bar(
    row=1, col=1, x=vol["year"].astype(str), y=vol["cancelled"],
    name="Cancelled", marker_color=RED
)
fig_vol.add_bar(
    row=1, col=2, x=vol["year"].astype(str), y=vol["total_hours"],
    name="Total Hours", marker_color=BLUE, yaxis="y2"
)
# Avg hours as a line on secondary y
fig_vol.add_scatter(
    row=1, col=2, x=vol["year"].astype(str), y=vol["avg_hours"],
    name="Avg hrs/session", mode="lines+markers+text",
    line_color=ORANGE, text=vol["avg_hours"], textposition="top center"
)
fig_vol.update_layout(
    title_text="<b>Training Volume — CACEIS Group</b>",
    barmode="stack", plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", legend=dict(orientation="h", y=-0.15),
    height=420
)
fig_vol.show()

# ── Completion rate bar ─────────────────────────────────────────────────────
fig_comp = px.bar(
    vol, x="year", y="completion_pct",
    text="completion_pct", color_discrete_sequence=[TEAL],
    title="<b>Training Completion Rate by Year (%)</b><br>"
          "<sup>Réalisé / Total sessions</sup>",
    labels={"completion_pct": "%", "year": ""}
)
fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_comp.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis_range=[0, 105], font_family="Arial",
    xaxis=dict(tickvals=vol["year"].tolist(), type="category")
)
fig_comp.show()

print(vol[["year","sessions","completed","cancelled","total_hours","avg_hours","completion_pct"]].to_string(index=False))
"""))

# ─────────────────────────────────────────────
# 2.2 DELIVERY MODES & TOP PROVIDERS
# ─────────────────────────────────────────────
cells.append(md("### 2.2 Delivery Modes & Top Training Providers"))

cells.append(code("""\
# ── Delivery modes (from Quick Review) ────────────────────────────────────
modes = con.execute(\"\"\"
    SELECT mode, COUNT(*) AS sessions
    FROM training_quick_review
    WHERE mode IS NOT NULL
    GROUP BY mode
    ORDER BY sessions DESC
\"\"\").df()

fig_mode = px.pie(
    modes, names="mode", values="sessions",
    color_discrete_sequence=px.colors.qualitative.Set2,
    title="<b>Training Delivery Mode Breakdown</b>",
    hole=0.4
)
fig_mode.update_traces(textinfo="percent+label", pull=[0.03]*len(modes))
fig_mode.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial"
)
fig_mode.show()

# ── Top 15 external providers ──────────────────────────────────────────────
providers = con.execute(\"\"\"
    SELECT provider,
           COUNT(*)                    AS sessions,
           ROUND(SUM(hours))           AS total_hours,
           ROUND(AVG(hours), 1)        AS avg_hours
    FROM training_records
    WHERE status = 'Réalisé'
      AND provider != 'INTERNE'
      AND provider IS NOT NULL
    GROUP BY provider
    ORDER BY sessions DESC
    LIMIT 15
\"\"\").df()

fig_prov = px.bar(
    providers, x="sessions", y="provider", orientation="h",
    color="total_hours", color_continuous_scale="Teal",
    title="<b>Top 15 External Training Providers</b><br>"
          "<sup>Completed sessions only · Internal sessions excluded</sup>",
    labels={"sessions": "Sessions", "provider": "", "total_hours": "Total Hours"},
    text="sessions", hover_data=["avg_hours"]
)
fig_prov.update_traces(textposition="outside")
fig_prov.update_layout(
    yaxis=dict(autorange="reversed"),
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", coloraxis_showscale=True
)
fig_prov.show()
"""))

# ─────────────────────────────────────────────
# 2.3 QUICK REVIEW – SATISFACTION
# ─────────────────────────────────────────────
cells.append(md("""\
### 2.3 Training Satisfaction — Quick Review (Immediate Feedback)
Post-training survey completed on the day (1–5 scale). 4,246 completed out of 9,706 sent.
"""))

cells.append(code("""\
# ── Radar / grouped bar of all rating dimensions ──────────────────────────
rating_cols = [
    "note_generale", "qualite_organisation", "qualite_animation",
    "qualite_contenu", "adapte_objectifs", "qualite_formateur",
    "maintien_interet", "objectifs_atteints",
    "equilibre_th_pratique", "organisation_pratique", "recommandation_collegue"
]
labels = [
    "Overall", "Organisation", "Animation", "Content",
    "Adapted to objectives", "Trainer quality", "Interest maintained",
    "Objectives achieved", "Theory/Practice balance", "Logistics", "Would recommend"
]

avgs = con.execute(f\"\"\"
    SELECT
        {', '.join(f'ROUND(AVG("{c}"), 2) AS {c}' for c in rating_cols if c in qr.columns)}
    FROM training_quick_review
    WHERE note_generale IS NOT NULL
\"\"\").df()

# Build long-form for plotly
valid_cols = [c for c in rating_cols if c in avgs.columns]
valid_labels = [labels[rating_cols.index(c)] for c in valid_cols]
means = [avgs[c].values[0] for c in valid_cols]

rating_df = pd.DataFrame({"dimension": valid_labels, "avg_score": means})
rating_df = rating_df.dropna(subset=["avg_score"])   # exclude text-only Likert cols
rating_df = rating_df.sort_values("avg_score", ascending=True)

fig_rat = px.bar(
    rating_df, x="avg_score", y="dimension", orientation="h",
    color="avg_score", color_continuous_scale="Teal",
    range_color=[3.5, 5.0],
    title="<b>Training Satisfaction Scores — Quick Review</b><br>"
          "<sup>Average rating (1–5) · n = 4,246 completed surveys</sup>",
    labels={"avg_score": "Avg Score (max 5)", "dimension": ""},
    text="avg_score"
)
fig_rat.update_traces(texttemplate="%{text:.2f}", textposition="outside")
fig_rat.add_vline(x=4.0, line_dash="dash", line_color="#ccc",
                  annotation_text="4.0", annotation_position="top")
fig_rat.update_layout(
    xaxis_range=[3.5, 5.1],
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", coloraxis_showscale=False
)
fig_rat.show()

# ── Score distribution for overall rating ─────────────────────────────────
score_dist = con.execute(\"\"\"
    SELECT ROUND(note_generale) AS score, COUNT(*) AS count
    FROM training_quick_review
    WHERE note_generale IS NOT NULL
    GROUP BY score
    ORDER BY score
\"\"\").df()

fig_dist = px.bar(
    score_dist, x="score", y="count",
    color_discrete_sequence=[TEAL],
    title="<b>Distribution of Overall Training Score (Note générale)</b>",
    labels={"score": "Score (1–5)", "count": "Responses"},
    text="count"
)
fig_dist.update_traces(textposition="outside")
fig_dist.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial"
)
fig_dist.show()
"""))

# ─────────────────────────────────────────────
# 2.4 COLD REVIEW – KNOWLEDGE TRANSFER
# ─────────────────────────────────────────────
cells.append(md("""\
### 2.4 Knowledge Transfer — Cold Review (Delayed Impact)
Survey sent weeks/months after training to measure behavioural transfer. 3,318 completed out of 8,647 sent.
"""))

cells.append(code("""\
# ── Binary impact questions (% Oui) ───────────────────────────────────────
binary_cols = [
    "impact_confiance", "impact_quotidien", "impact_qualite_travail",
    "impact_perfectionnement", "impact_nouvelles_competences"
]
binary_labels = [
    "Improved confidence",
    "Easier daily work",
    "Better work quality",
    "Deepened existing skills",
    "Developed new skills"
]

impact_rows = []
for col, lbl in zip(binary_cols, binary_labels):
    if col in cr.columns:
        vc = cr[col].value_counts()
        oui = vc.get("Oui", 0)
        total = vc.sum()
        impact_rows.append({"question": lbl, "pct_yes": round(oui/total*100, 1)})

impact_df = pd.DataFrame(impact_rows).sort_values("pct_yes")

fig_imp = px.bar(
    impact_df, x="pct_yes", y="question", orientation="h",
    color="pct_yes", color_continuous_scale="Teal",
    title="<b>Training Impact — % Employees Reporting Positive Effect</b><br>"
          "<sup>Cold Review · n = 3,318 completed responses</sup>",
    labels={"pct_yes": "% Yes", "question": ""},
    text="pct_yes"
)
fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
fig_imp.add_vline(x=70, line_dash="dash", line_color="#ccc",
                  annotation_text="70%", annotation_position="top")
fig_imp.update_layout(
    xaxis_range=[50, 100],
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", coloraxis_showscale=False
)
fig_imp.show()

# ── 4-level satisfaction questions ────────────────────────────────────────
four_cols = ["repondu_attentes", "adequation_metier", "recommandation", "utilisation_connaissances"]
four_labels = ["Met initial expectations", "Aligned with job reality",
               "Would recommend", "Using acquired knowledge"]

four_rows = []
for col, lbl in zip(four_cols, four_labels):
    if col in cr.columns:
        vc = cr[col].value_counts()
        for val, cnt in vc.items():
            four_rows.append({"question": lbl, "response": str(val), "count": cnt})

four_df = pd.DataFrame(four_rows)

# Map to Positive / Partial / Negative
def _sentiment(r):
    r = str(r).lower()
    if "tout à fait" in r or "tout a fait" in r:
        return "Strongly yes"
    if "en partie" in r:
        return "Partially yes"
    if "pas vraiment" in r:
        return "Not really"
    if "pas du tout" in r:
        return "Not at all"
    return r

four_df["sentiment"] = four_df["response"].apply(_sentiment)
four_agg = four_df.groupby(["question","sentiment"])["count"].sum().reset_index()
four_agg["pct"] = four_agg.groupby("question")["count"].transform(lambda x: x/x.sum()*100).round(1)

fig_four = px.bar(
    four_agg, x="pct", y="question", color="sentiment", orientation="h",
    barmode="stack",
    color_discrete_map={
        "Strongly yes": TEAL, "Partially yes": "#80CBC4",
        "Not really": ORANGE, "Not at all": RED
    },
    title="<b>Cold Review — Satisfaction & Transfer (4-level scale)</b>",
    labels={"pct": "%", "question": "", "sentiment": ""},
    category_orders={"sentiment": ["Strongly yes","Partially yes","Not really","Not at all"]}
)
fig_four.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", legend=dict(orientation="h", y=-0.15)
)
fig_four.show()
"""))

# ─────────────────────────────────────────────
# 2.5 TRAINING KPIs
# ─────────────────────────────────────────────
cells.append(md("### 2.5 Training KPIs — Computed Values"))

cells.append(code("""\
# ── KPI-5: Training Completion Rate ───────────────────────────────────────
completion_rate = con.execute(\"\"\"
    SELECT ROUND(COUNT(CASE WHEN status='Réalisé' THEN 1 END)*100.0/COUNT(*), 1)
    FROM training_records
\"\"\").fetchone()[0]

# ── Average training hours per employee per year ───────────────────────────
hrs_per_emp = con.execute(\"\"\"
    SELECT year,
        COUNT(DISTINCT employee_code)           AS unique_employees,
        ROUND(SUM(CASE WHEN status='Réalisé' THEN hours ELSE 0 END))  AS total_hours,
        ROUND(SUM(CASE WHEN status='Réalisé' THEN hours ELSE 0 END)
              / COUNT(DISTINCT employee_code), 1)                     AS avg_hrs_per_emp
    FROM training_records
    GROUP BY year ORDER BY year
\"\"\").df()

# ── Quick Review: overall satisfaction score ──────────────────────────────
sat_score = con.execute(\"\"\"
    SELECT ROUND(AVG(note_generale), 2) FROM training_quick_review
    WHERE note_generale IS NOT NULL
\"\"\").fetchone()[0]

# ── Cold Review: knowledge utilisation rate ───────────────────────────────
knowledge_use_rate = con.execute(\"\"\"
    SELECT ROUND(
        COUNT(CASE WHEN utilisation_connaissances IN ('Oui, tout à fait','Oui, en partie') THEN 1 END)
        * 100.0 / COUNT(CASE WHEN utilisation_connaissances IS NOT NULL THEN 1 END), 1)
    FROM training_cold_review
\"\"\").fetchone()[0]

# ── Cold Review: recommendation rate ─────────────────────────────────────
reco_rate = con.execute(\"\"\"
    SELECT ROUND(
        COUNT(CASE WHEN recommandation IN ('Oui, tout à fait','Oui, en partie') THEN 1 END)
        * 100.0 / COUNT(CASE WHEN recommandation IS NOT NULL THEN 1 END), 1)
    FROM training_cold_review
\"\"\").fetchone()[0]

print("=" * 68)
print(f"{'KPI':<8} {'Name':<38} {'Value'}")
print("=" * 68)
print(f"{'KPI-5':<8} {'Training Completion Rate':<38} {completion_rate}%")
print(f"{'—':<8} {'Avg Training Satisfaction (1–5)':<38} {sat_score}/5.00")
print(f"{'—':<8} {'Knowledge Transfer Rate':<38} {knowledge_use_rate}%  (using acquired skills)")
print(f"{'—':<8} {'Training Recommendation Rate':<38} {reco_rate}%  (would recommend)")
print("=" * 68)

print("\\nTraining hours per employee:")
print(hrs_per_emp.to_string(index=False))
print("\\n→ KPI-4 (Training/Personnel cost ratio) computed in Part 3 — Finance.")
"""))

# ═════════════════════════════════════════════
# PART 3 – FINANCE
# ═════════════════════════════════════════════
cells.append(md("""\
---
## Part 3 — Finance
### Pipeline: Bronze ingestion → Silver cleaning → DuckDB Gold tables

Source file (Finance folder):
- `AlbertSchool_CACEIS_PL-FTE_22-25_Sent.xlsx`
  - **Synthese_PL** — P&L 2022–2025 (all subsidiaries + Europe only), values in k€
  - **Synthese_ETP** — FTE end-of-year & average 2022–2025 (total + Europe + CDI/CDD split)

KPIs computed here: **KPI-1 HC-ROI**, **KPI-2 Revenue/FTE**, **KPI-4 Training Investment Rate**
"""))

cells.append(code("""\
# ── INGEST: Finance Data ───────────────────────────────────────────────────
FIN_DIR = BASE_DIR + "/Finance"
FIN_FILE = FIN_DIR + "/AlbertSchool_CACEIS_PL-FTE_22-25_Sent.xlsx"
print("Loading Finance data…")

YEARS = [2022, 2023, 2024, 2025]

# ── Parse Synthese_PL ──────────────────────────────────────────────────────
df_pl_raw = pd.read_excel(FIN_FILE, sheet_name="Synthese_PL", header=None)

# Row indices (0-based): metric starts row 1, data in cols 1-4 (all) & 7-10 (europe)
METRICS = {
    "Net Commission Income": 1,
    "Net Interest Margin":   2,
    "Other Income":          3,
    "PNB":                   4,
    "Remunerations":         5,
    "Recrutement":           6,
    "Formation":             7,
    "Other_Personnel":       8,
    "Total_Personnel":       9,
    "Other_Operating":       10,
    "Total_Operating":       11,
    "Gross_Op_Income":       12,
}

pl_rows = []
for metric, row_idx in METRICS.items():
    for i, yr in enumerate(YEARS):
        pl_rows.append({
            "year": yr, "scope": "all",
            "metric": metric,
            "value_keur": float(df_pl_raw.iloc[row_idx, i + 1])
        })
        pl_rows.append({
            "year": yr, "scope": "europe",
            "metric": metric,
            "value_keur": float(df_pl_raw.iloc[row_idx, i + 7])
        })

pl_df = pd.DataFrame(pl_rows)

con.execute("DROP TABLE IF EXISTS finance_pl")
con.execute("CREATE TABLE finance_pl AS SELECT * FROM pl_df")
print(f"  finance_pl:   {len(pl_df)} rows  ({len(METRICS)} metrics × 4 years × 2 scopes)")

# ── Parse Synthese_ETP ─────────────────────────────────────────────────────
df_fte_raw = pd.read_excel(FIN_FILE, sheet_name="Synthese_ETP", header=None)
# Row 2 = TOTAL all, Row 6 = TOTAL Europe
# Col layout: 2+i*2 = end FTE, 3+i*2 = avg FTE  (for year index i=0..3)

fte_rows = []
for i, yr in enumerate(YEARS):
    for scope, row_idx in [("all", 2), ("europe", 6)]:
        fte_rows.append({
            "year":     yr,
            "scope":    scope,
            "fte_end":  float(df_fte_raw.iloc[row_idx, 2 + i * 2]),
            "fte_avg":  float(df_fte_raw.iloc[row_idx, 3 + i * 2]),
        })

fte_df = pd.DataFrame(fte_rows)

con.execute("DROP TABLE IF EXISTS finance_fte")
con.execute("CREATE TABLE finance_fte AS SELECT * FROM fte_df")
print(f"  finance_fte:  {len(fte_df)} rows  ({len(YEARS)} years × 2 scopes)")

# ── Compute finance_kpis (Gold) ────────────────────────────────────────────
pl_wide = pl_df[pl_df.scope == "all"].pivot(index="year", columns="metric", values="value_keur").reset_index()
fte_all = fte_df[fte_df.scope == "all"][["year","fte_avg","fte_end"]]

kpis = pl_wide.merge(fte_all, on="year")

kpis["hc_roi"]               = kpis["PNB"] / kpis["Total_Personnel"].abs()
kpis["pnb_per_fte_keur"]     = kpis["PNB"] / kpis["fte_avg"]
kpis["goi_per_fte_keur"]     = kpis["Gross_Op_Income"] / kpis["fte_avg"]
kpis["personnel_per_fte_keur"]= kpis["Total_Personnel"].abs() / kpis["fte_avg"]
kpis["training_pct_personnel"]= kpis["Formation"].abs() / kpis["Total_Personnel"].abs() * 100
kpis["personnel_pct_pnb"]    = kpis["Total_Personnel"].abs() / kpis["PNB"] * 100
kpis["pnb_growth_pct"]       = kpis["PNB"].pct_change() * 100
kpis["goi_growth_pct"]       = kpis["Gross_Op_Income"].pct_change() * 100

kpis_clean = kpis[["year","hc_roi","pnb_per_fte_keur","goi_per_fte_keur",
                    "personnel_per_fte_keur","training_pct_personnel",
                    "personnel_pct_pnb","pnb_growth_pct","goi_growth_pct"]].round(3)

con.execute("DROP TABLE IF EXISTS finance_kpis")
con.execute("CREATE TABLE finance_kpis AS SELECT * FROM kpis_clean")
print(f"  finance_kpis: {len(kpis_clean)} rows  (1 row per year)")

print("\\n✓ Finance pipeline complete")
print(kpis_clean.to_string(index=False))
"""))

# ─────────────────────────────────────────────
# 3.1 P&L OVERVIEW
# ─────────────────────────────────────────────
cells.append(md("### 3.1 P&L Overview — CACEIS Group (all subsidiaries, k€)"))

cells.append(code("""\
# ── Main P&L metrics over time ─────────────────────────────────────────────
pl_key = con.execute(\"\"\"
    SELECT year,
        MAX(CASE WHEN metric='PNB'             THEN  value_keur END) AS pnb,
        MAX(CASE WHEN metric='Total_Personnel' THEN -value_keur END) AS personnel_costs,
        MAX(CASE WHEN metric='Other_Operating' THEN -value_keur END) AS other_op_costs,
        MAX(CASE WHEN metric='Gross_Op_Income' THEN  value_keur END) AS goi
    FROM finance_pl WHERE scope='all'
    GROUP BY year ORDER BY year
\"\"\").df()

# ── Grouped bar: revenue vs cost components ───────────────────────────────
fig_pl = go.Figure()
fig_pl.add_bar(name="PNB (Revenue)",        x=pl_key["year"].astype(str),
               y=pl_key["pnb"],             marker_color=TEAL,   text=pl_key["pnb"].map("{:,.0f}".format), textposition="outside")
fig_pl.add_bar(name="Total Personnel Costs",x=pl_key["year"].astype(str),
               y=pl_key["personnel_costs"], marker_color=ORANGE, text=pl_key["personnel_costs"].map("{:,.0f}".format), textposition="outside")
fig_pl.add_bar(name="Other Operating Costs",x=pl_key["year"].astype(str),
               y=pl_key["other_op_costs"],  marker_color=RED,    text=pl_key["other_op_costs"].map("{:,.0f}".format), textposition="outside")
fig_pl.add_bar(name="Gross Op. Income (GOI)",x=pl_key["year"].astype(str),
               y=pl_key["goi"],             marker_color=BLUE)
fig_pl.update_layout(
    barmode="group",
    title="<b>P&L Overview — CACEIS Group (k€)</b><br>"
          "<sup>PNB grew +68% from 2022 to 2025 driven by the 2023 merger</sup>",
    yaxis_title="k€", xaxis_title="",
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial",
    legend=dict(orientation="h", y=-0.18)
)
fig_pl.show()

# ── FTE evolution ──────────────────────────────────────────────────────────
fte_plot = con.execute(\"\"\"
    SELECT year, scope,
           ROUND(fte_avg) AS fte_avg, ROUND(fte_end) AS fte_end
    FROM finance_fte ORDER BY year, scope
\"\"\").df()

fig_fte = px.line(
    fte_plot[fte_plot.scope=="all"], x="year", y="fte_avg",
    markers=True, color_discrete_sequence=[TEAL],
    title="<b>Average FTE Evolution — CACEIS Group</b><br>"
          "<sup>+61% FTE jump in 2023 from merger with CACEIS Bank</sup>",
    labels={"fte_avg": "Avg FTE", "year": ""},
    text="fte_avg"
)
fte_eu = fte_plot[fte_plot.scope=="europe"]
fig_fte.add_scatter(x=fte_eu["year"], y=fte_eu["fte_avg"],
                    name="Europe only", mode="lines+markers",
                    line=dict(color=BLUE, dash="dash"))
fig_fte.update_traces(texttemplate="%{text:,.0f}", textposition="top center",
                      selector=dict(name="fte_avg"))
fig_fte.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", showlegend=True,
    yaxis_range=[3000, 7500]
)
fig_fte.show()
"""))

# ─────────────────────────────────────────────
# 3.2 HUMAN CAPITAL KPIs
# ─────────────────────────────────────────────
cells.append(md("""\
### 3.2 Human Capital ROI & Productivity KPIs
**KPI-1: HC-ROI** = PNB / Total Personnel Costs — how many € of revenue per € of people spend.
**KPI-2: Revenue per FTE** = PNB / Average FTE — value generated per employee.
"""))

cells.append(code("""\
fk = con.execute("SELECT * FROM finance_kpis ORDER BY year").df()

# ── KPI-1: HC-ROI ──────────────────────────────────────────────────────────
fig_roi = px.bar(
    fk, x="year", y="hc_roi",
    text=fk["hc_roi"].map("{:.2f}x".format),
    color_discrete_sequence=[TEAL],
    title="<b>KPI-1 — Human Capital ROI (HC-ROI)</b><br>"
          "<sup>PNB / Total Personnel Costs · stable ~2.7× through merger and growth</sup>",
    labels={"hc_roi": "HC-ROI (×)", "year": ""}
)
fig_roi.update_traces(textposition="outside")
fig_roi.add_hline(y=2.7, line_dash="dot", line_color="#aaa",
                  annotation_text="2.7× benchmark", annotation_position="top right")
fig_roi.update_layout(
    yaxis_range=[0, 3.5], plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial",
    xaxis=dict(tickvals=fk["year"].tolist(), type="category")
)
fig_roi.show()

# ── KPI-2: PNB per FTE & GOI per FTE ─────────────────────────────────────
fig_fte_kpi = make_subplots(rows=1, cols=2,
    subplot_titles=("PNB per FTE (k€)", "Gross Op. Income per FTE (k€)"))

fig_fte_kpi.add_bar(row=1, col=1, x=fk["year"].astype(str), y=fk["pnb_per_fte_keur"].round(1),
                    text=fk["pnb_per_fte_keur"].round(1), marker_color=TEAL, name="PNB/FTE")
fig_fte_kpi.add_bar(row=1, col=2, x=fk["year"].astype(str), y=fk["goi_per_fte_keur"].round(1),
                    text=fk["goi_per_fte_keur"].round(1), marker_color=BLUE, name="GOI/FTE")

for col in [1, 2]:
    fig_fte_kpi.update_traces(texttemplate="%{text:.1f}", textposition="outside",
                               selector={"col": col})

fig_fte_kpi.update_layout(
    title_text="<b>KPI-2 — Revenue & Profitability per FTE</b><br>"
               "<sup>2023 dip from merger FTE dilution · full recovery 2024</sup>",
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", showlegend=False, height=420
)
fig_fte_kpi.show()

print("Key insight: PNB/FTE dipped in 2023 (263k€) as FTE grew +61% before revenue scaled.")
print(f"By 2025 PNB/FTE fully recovered to {fk.loc[fk.year==2025,'pnb_per_fte_keur'].values[0]:.1f}k€ (+{(fk.loc[fk.year==2025,'pnb_per_fte_keur'].values[0]/fk.loc[fk.year==2022,'pnb_per_fte_keur'].values[0]-1)*100:.1f}% vs 2022)")
"""))

# ─────────────────────────────────────────────
# 3.3 COST STRUCTURE
# ─────────────────────────────────────────────
cells.append(md("### 3.3 Cost Structure & Training Investment"))

cells.append(code("""\
# ── Cost breakdown as % of PNB ─────────────────────────────────────────────
cost_pct = con.execute(\"\"\"
    SELECT p.year,
        ROUND(p_per.value_keur * (-1) / p_pnb.value_keur * 100, 1) AS personnel_pct,
        ROUND(p_other.value_keur * (-1) / p_pnb.value_keur * 100, 1) AS other_op_pct
    FROM finance_pl p
    JOIN finance_pl p_per   ON p.year = p_per.year   AND p_per.metric='Total_Personnel' AND p_per.scope='all'
    JOIN finance_pl p_other ON p.year = p_other.year AND p_other.metric='Other_Operating' AND p_other.scope='all'
    JOIN finance_pl p_pnb   ON p.year = p_pnb.year   AND p_pnb.metric='PNB' AND p_pnb.scope='all'
    WHERE p.metric='PNB' AND p.scope='all'
    ORDER BY p.year
\"\"\").df()

fig_cost = go.Figure()
fig_cost.add_bar(name="Personnel (% PNB)", x=cost_pct["year"].astype(str),
                 y=cost_pct["personnel_pct"], marker_color=ORANGE,
                 text=cost_pct["personnel_pct"].map("{:.1f}%".format), textposition="inside")
fig_cost.add_bar(name="Other Operating (% PNB)", x=cost_pct["year"].astype(str),
                 y=cost_pct["other_op_pct"], marker_color=RED,
                 text=cost_pct["other_op_pct"].map("{:.1f}%".format), textposition="inside")
fig_cost.update_layout(
    barmode="stack",
    title="<b>Cost Structure as % of PNB</b><br>"
          "<sup>Remaining % = Gross Operating Income margin</sup>",
    yaxis_title="% of PNB", yaxis_range=[0, 120],
    plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial", legend=dict(orientation="h", y=-0.15)
)
fig_cost.show()

# ── KPI-4: Training investment rate ───────────────────────────────────────
fig_train = px.bar(
    fk, x="year", y="training_pct_personnel",
    text=fk["training_pct_personnel"].map("{:.2f}%".format),
    color_discrete_sequence=[PURPLE],
    title="<b>KPI-4 — Training Investment Rate</b><br>"
          "<sup>Formation costs / Total Personnel Costs — declining trend 2023→2025</sup>",
    labels={"training_pct_personnel": "% of Personnel Costs", "year": ""}
)
fig_train.update_traces(textposition="outside")
fig_train.update_layout(
    yaxis_range=[0, 1.4], plot_bgcolor="white", paper_bgcolor="white",
    font_family="Arial",
    xaxis=dict(tickvals=fk["year"].tolist(), type="category")
)
fig_train.show()

# Absolute training spend
train_abs = con.execute(\"\"\"
    SELECT year, ROUND(-value_keur) AS formation_keur
    FROM finance_pl WHERE metric='Formation' AND scope='all'
    ORDER BY year
\"\"\").df()
print("Training costs (k€):")
print(train_abs.to_string(index=False))
print("Note: Despite revenue growing +68%, training spend declined from 6,283 k€ (2023) to 5,119 k€ (2025).")
"""))

# ─────────────────────────────────────────────
# 3.4 FINANCE KPIs SUMMARY
# ─────────────────────────────────────────────
cells.append(md("### 3.4 Finance KPIs — Computed Values"))

cells.append(code("""\
fk_print = con.execute("SELECT * FROM finance_kpis ORDER BY year").df()

print("=" * 78)
print(f"{'Year':<6} {'HC-ROI':>8} {'PNB/FTE':>10} {'GOI/FTE':>10} {'Train%':>8} {'Pers%PNB':>10}")
print(f"{'':6} {'(×)':>8} {'(k€)':>10} {'(k€)':>10} {'Pers.':>8} {'':>10}")
print("=" * 78)
for _, r in fk_print.iterrows():
    print(f"{int(r.year):<6} {r.hc_roi:>8.2f}× {r.pnb_per_fte_keur:>9.1f}k {r.goi_per_fte_keur:>9.1f}k "
          f"{r.training_pct_personnel:>7.2f}% {r.personnel_pct_pnb:>9.1f}%")
print("=" * 78)

# 3 key takeaways
pnb_growth = (fk_print.iloc[-1]["pnb_per_fte_keur"] / fk_print.iloc[0]["pnb_per_fte_keur"] - 1) * 100
goi_growth  = (fk_print.iloc[-1]["goi_per_fte_keur"] / fk_print.iloc[0]["goi_per_fte_keur"] - 1) * 100
train_delta = fk_print.iloc[-1]["training_pct_personnel"] - fk_print.iloc[0]["training_pct_personnel"]

print(f"\\n3 Key Finance Insights:")
print(f"  1. HC-ROI: consistently {fk_print['hc_roi'].mean():.2f}× — every €1 of people spend generates ~2.7€ PNB")
print(f"  2. Productivity/FTE: PNB/FTE {pnb_growth:+.1f}% · GOI/FTE {goi_growth:+.1f}% over 2022–2025")
print(f"  3. Training investment: {train_delta:+.2f}pp vs 2022 — declining while revenue grows (risk signal)")
"""))

# ═══════════════════════════════════════════════════════════════════
# PART 4 — GOVERNANCE, DIVERSITY & SOCIAL PROGRAMS
# ═══════════════════════════════════════════════════════════════════
cells.append(md("""\
## Part 4 — Governance, Diversity & Social Programs
### Pipeline: Bronze ingestion → Silver cleaning → DuckDB Gold tables

Source files (Governance folder):

| File | Content |
|------|---------|
| `Bilan CACEIS Groupe CDP 2023 pour CAsa.xlsx` | Be Generous grants 2023 |
| `Reporting CACEIS Groupe Be Generous 2024 pour CASA.xlsx` | Be Generous grants 2024 |
| `Bilan Groupe Be Generous CACEIS 2025.xlsx` | Be Generous grants 2025 |
| `We Care - Bilan 2025.xlsx` | QVCT / D&I actions 2025 |
| `Bilan Social 2023 VF.pdf` + `Bilan Social 2024.pdf` | Key social indicators (extracted) |
| `Suivi accord mixité diversité QVT 2024 vDef.pdf` | Gender & pay gap indicators |

**DuckDB tables created:** `governance_be_generous` · `governance_we_care` · `governance_social_kpis` · `governance_gender_kpis`
"""))

# ─────────────────────────────────────────────
# 4.0 INGEST
# ─────────────────────────────────────────────
cells.append(code("""\
# ── INGEST: Governance Data ────────────────────────────────────────────────
GOV_DIR = BASE_DIR + "/Governance"
print("Loading Governance data...")

# ── 1. Be Generous / CDP grants ────────────────────────────────────────────
def _load_laureats(filepath, year, sheet_idx, theme_col):
    df = pd.read_excel(filepath, sheet_name=sheet_idx, header=0)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(subset=[df.columns[3]])
    df["year"]        = year
    df["entity"]      = df.iloc[:, 0].astype(str).str.strip()
    df["association"] = df.iloc[:, 3].astype(str).str.strip()
    df["amount"]      = pd.to_numeric(df.iloc[:, 4], errors="coerce")
    raw_theme         = df.iloc[:, theme_col].astype(str).str.strip()
    # Normalise theme labels across years
    replace_map = {
        "Insertion et sport":    "Social & insertion",
        "Social et insertion":   "Social & insertion",
        "Culture et patrimoine": "Culture & patrimoine",
        "Sant\\u00e9 et recherche":  "Sant\\u00e9 & recherche",
        "Solidarit\\u00e9 internationale": "Solidarit\\u00e9",
        "Solidarit\\u00e9 et sant\\u00e9":  "Solidarit\\u00e9 & sant\\u00e9",
        "Solidarit\\u00e9 & sant\\u00e9 ":  "Solidarit\\u00e9 & sant\\u00e9",
    }
    df["theme"] = raw_theme.replace(replace_map)
    return df[["year", "entity", "association", "amount", "theme"]].dropna(subset=["amount"])

bg23 = _load_laureats(
    GOV_DIR + "/Bilan CACEIS Groupe CDP 2023 pour CAsa.xlsx",              2023, 1, 7)
bg24 = _load_laureats(
    GOV_DIR + "/Reporting CACEIS Groupe Be Generous 2024 pour CASA.xlsx", 2024, 0, 7)
bg25 = _load_laureats(
    GOV_DIR + "/Bilan Groupe Be Generous CACEIS 2025.xlsx",               2025, 1, 6)

bg_all = pd.concat([bg23, bg24, bg25], ignore_index=True)
bg_all = bg_all[bg_all["entity"].str.contains("CACEIS", na=False)]
bg_all["theme"] = bg_all["theme"].fillna("Autre")
# Tag scope: 2023/2024 = France only; 2025 = Group (5 subsidiaries)
bg_all["scope"] = bg_all["entity"].apply(
    lambda e: "France" if "France" in e or "(France)" in e else "Group (non-FR)"
)
con.execute("DROP TABLE IF EXISTS governance_be_generous")
con.execute("CREATE TABLE governance_be_generous AS SELECT * FROM bg_all")
print(f"  governance_be_generous: {len(bg_all)} rows | years {sorted(bg_all.year.unique())}")
print("    2023/2024 = CACEIS France only | 2025 = CACEIS Group (5 subsidiaries — international expansion)")

# ── 2. We Care 2025 QVCT actions ──────────────────────────────────────────
wc_raw = pd.read_excel(GOV_DIR + "/We Care - Bilan 2025.xlsx", sheet_name="Data", header=0)
wc_raw.columns = ["theme", "action_type", "count", "participants", "scope", "name"]
wc = wc_raw[wc_raw["theme"].notna()].copy()
wc["count"]        = pd.to_numeric(wc["count"],        errors="coerce")
wc["participants"] = pd.to_numeric(wc["participants"], errors="coerce")
wc = wc.dropna(subset=["count"])
con.execute("DROP TABLE IF EXISTS governance_we_care")
con.execute("CREATE TABLE governance_we_care AS SELECT * FROM wc")
print(f"  governance_we_care:     {len(wc)} rows | {wc.theme.nunique()} themes")

# ── 3. Bilan Social KPIs (extracted from PDFs) ─────────────────────────────
bs_kpis = pd.DataFrame([
    {"year":2021, "headcount_fr":1835, "pct_part_time":None, "absenteeism_pct":None,
     "avg_age":None, "avg_seniority":None, "training_spend_eur":5050609, "training_pct_payroll":4.09},
    {"year":2022, "headcount_fr":1835, "pct_part_time":8.4,  "absenteeism_pct":4.0,
     "avg_age":43.7, "avg_seniority":13.0, "training_spend_eur":6109434, "training_pct_payroll":4.64},
    {"year":2023, "headcount_fr":1835, "pct_part_time":8.4,  "absenteeism_pct":4.0,
     "avg_age":43.7, "avg_seniority":13.0, "training_spend_eur":6970388, "training_pct_payroll":5.54},
    {"year":2024, "headcount_fr":2043, "pct_part_time":7.8,  "absenteeism_pct":4.0,
     "avg_age":43.8, "avg_seniority":13.2, "training_spend_eur":None,    "training_pct_payroll":None},
])
con.execute("DROP TABLE IF EXISTS governance_social_kpis")
con.execute("CREATE TABLE governance_social_kpis AS SELECT * FROM bs_kpis")
print(f"  governance_social_kpis: {len(bs_kpis)} rows")

# ── 4. Gender pay gap KPIs (from QVT Accord 2023/2024) ────────────────────
gender_kpis = pd.DataFrame([
    {"year":2023,"classification":"F","female_salary":37259,"male_salary":37359,"gap_pct":-0.3},
    {"year":2023,"classification":"G","female_salary":42709,"male_salary":42818,"gap_pct":-0.3},
    {"year":2023,"classification":"H","female_salary":46977,"male_salary":46748,"gap_pct": 0.5},
    {"year":2023,"classification":"I","female_salary":53999,"male_salary":53999,"gap_pct": 0.0},
    {"year":2024,"classification":"F","female_salary":37640,"male_salary":37288,"gap_pct": 0.9},
    {"year":2024,"classification":"G","female_salary":42497,"male_salary":42541,"gap_pct":-0.1},
    {"year":2024,"classification":"H","female_salary":45696,"male_salary":45892,"gap_pct":-0.4},
    {"year":2024,"classification":"I","female_salary":51251,"male_salary":50885,"gap_pct": 0.7},
])
con.execute("DROP TABLE IF EXISTS governance_gender_kpis")
con.execute("CREATE TABLE governance_gender_kpis AS SELECT * FROM gender_kpis")
print(f"  governance_gender_kpis: {len(gender_kpis)} rows")

print("\\n✓ Governance pipeline complete")
"""))

# ─────────────────────────────────────────────
# 4.1 BE GENEROUS GRANTS
# ─────────────────────────────────────────────
cells.append(md("### 4.1 Be Generous — Employee Philanthropy Program"))

cells.append(code("""\
bg = con.execute("SELECT * FROM governance_be_generous").df()

# ── Chart 1: France vs non-FR stacked by year ────────────────────────────
by_scope = bg.groupby(["year","scope"]).agg(total=("amount","sum")).reset_index()
scope_order = ["France", "Group (non-FR)"]
fig_bg = px.bar(
    by_scope, x="year", y="total", color="scope", barmode="stack",
    category_orders={"scope": scope_order},
    color_discrete_map={"France": "#0D7680", "Group (non-FR)": "#6B3FA0"},
    title="<b>Be Generous — Total Grants by Year: France vs International (€)</b><br>"
          "<sup>International subsidiaries: Luxembourg, Germany, Netherlands, Switzerland</sup>",
    labels={"total":"Amount (€)", "year":"", "scope":""},
)
fig_bg.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    xaxis=dict(tickvals=[2023, 2024, 2025], type="category"),
    legend=dict(orientation="h", y=-0.15)
)
fig_bg.show()

# ── Chart 2: France grants by theme (2023–2025) ───────────────────────────
bg_fr   = bg[bg["scope"] == "France"]
by_ty_fr = bg_fr.groupby(["year","theme"]).agg(total=("amount","sum")).reset_index()
fig_fr = px.bar(
    by_ty_fr, x="year", y="total", color="theme", barmode="stack",
    title="<b>Be Generous — CACEIS France: Grants by Cause Theme (€)</b>",
    labels={"total":"Amount (€)", "year":"", "theme":"Theme"},
    color_discrete_sequence=px.colors.qualitative.Safe,
)
fig_fr.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    xaxis=dict(tickvals=[2023, 2024, 2025], type="category"),
    legend=dict(orientation="h", y=-0.28)
)
fig_fr.show()

# Summary
by_yr = bg.groupby(["year","scope"]).agg(grants=("amount","count"), total=("amount","sum")).reset_index()
print("\\nBe Generous — Grants by Year & Scope:")
print(by_yr.to_string(index=False))
print(f"\\n2025 insight: non-FR grants grew from 7 (2024) to"
      f" {int(bg[bg.year==2025].query('scope==\"Group (non-FR)\"')['amount'].count())} in 2025 "
      f"— international programme scaling")
"""))

# ─────────────────────────────────────────────
# 4.2 WE CARE QVCT ACTIONS
# ─────────────────────────────────────────────
cells.append(md("### 4.2 We Care — QVCT & D&I Actions 2025"))

cells.append(code("""\
wc_sum = con.execute(\"\"\"
    SELECT theme,
           SUM(count)        AS total_actions,
           SUM(participants) AS total_participants
    FROM governance_we_care
    GROUP BY theme
    ORDER BY total_participants DESC
\"\"\").df()

# Shorten long theme labels for display
def _short(t):
    t = str(t)
    if "Lutte" in t or "discrimin" in t: return "Anti-discrimination"
    if "Sant" in t or "QVCT" in t:       return "QVCT / Santé"
    if "Inclusion" in t or "Diversit" in t: return "D&I"
    return t

wc_sum["label"] = wc_sum["theme"].apply(_short)
wc_sorted = wc_sum.sort_values("total_participants")

fig_wc = px.bar(
    wc_sorted, x="total_participants", y="label",
    orientation="h",
    text=wc_sorted["total_participants"].astype(int),
    color="total_participants", color_continuous_scale="Teal",
    title="<b>We Care 2025 — Employee Participations by Theme</b><br>"
          "<sup>QVCT, Diversity & Inclusion, Solidarity, Work-Life Balance</sup>",
    labels={"total_participants":"Participants", "label":""},
)
fig_wc.update_traces(textposition="outside")
fig_wc.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    coloraxis_showscale=False
)
fig_wc.show()

print("\\nWe Care 2025 — Actions by type and theme:")
wc_detail = con.execute(\"\"\"
    SELECT theme, action_type, SUM(count) AS actions, SUM(participants) AS participants
    FROM governance_we_care
    GROUP BY theme, action_type
    ORDER BY participants DESC
\"\"\").df()
print(wc_detail.to_string(index=False))
"""))

# ─────────────────────────────────────────────
# 4.3 BILAN SOCIAL TRENDS
# ─────────────────────────────────────────────
cells.append(md("### 4.3 Bilan Social France — Social Investment & Headcount"))

cells.append(code("""\
from plotly.subplots import make_subplots
import plotly.graph_objects as go

bs      = con.execute("SELECT * FROM governance_social_kpis ORDER BY year").df()
bs_t    = bs.dropna(subset=["training_spend_eur"])

fig_bs = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Training Investment & % of Payroll", "Headcount France (31/12)"),
    specs=[[{"secondary_y": True}, {"secondary_y": False}]]
)

fig_bs.add_trace(go.Bar(
    x=bs_t["year"], y=bs_t["training_spend_eur"] / 1e6,
    name="Training spend (€M)", marker_color="#0D7680",
    text=bs_t["training_spend_eur"].map(lambda v: f"€{v/1e6:.2f}M"),
    textposition="outside"
), row=1, col=1, secondary_y=False)

fig_bs.add_trace(go.Scatter(
    x=bs_t["year"], y=bs_t["training_pct_payroll"],
    name="% of payroll", mode="lines+markers+text",
    text=bs_t["training_pct_payroll"].map(lambda v: f"{v:.2f}%"),
    textposition="top center",
    line=dict(color="#F5A623", width=2, dash="dot"),
    marker=dict(size=8)
), row=1, col=1, secondary_y=True)

fig_bs.add_trace(go.Bar(
    x=bs["year"].astype(int), y=bs["headcount_fr"],
    name="Headcount FR", marker_color="#6B3FA0",
    text=bs["headcount_fr"].astype(int), textposition="outside"
), row=1, col=2)

fig_bs.update_yaxes(title_text="Training Spend (€M)", secondary_y=False, row=1, col=1)
fig_bs.update_yaxes(title_text="% of payroll", secondary_y=True,  row=1, col=1, range=[3, 7])
fig_bs.update_yaxes(title_text="Employees", row=1, col=2, range=[0, 2600])
fig_bs.update_layout(
    title_text="<b>Bilan Social France — Key Indicators</b>",
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    legend=dict(orientation="h", y=-0.15)
)
fig_bs.show()

print("\\nBilan Social France KPIs:")
cols = ["year","headcount_fr","pct_part_time","absenteeism_pct","training_spend_eur","training_pct_payroll"]
print(bs[cols].to_string(index=False))
"""))

# ─────────────────────────────────────────────
# 4.4 GENDER PAY GAP
# ─────────────────────────────────────────────
cells.append(md("### 4.4 Gender Pay Gap — by Classification (France)"))

cells.append(code("""\
gk = con.execute("SELECT * FROM governance_gender_kpis ORDER BY year, classification").df()

fig_pay = px.bar(
    gk, x="classification", y=["female_salary", "male_salary"],
    facet_col="year", barmode="group",
    color_discrete_map={"female_salary": "#E91E8C", "male_salary": "#1F6FEB"},
    title="<b>Annual Base Salary by Classification & Gender (€)</b><br>"
          "<sup>France — constant population 3 years | QVT Accord 2023/2024</sup>",
    labels={"value": "Annual Salary (€)", "classification": "Classification", "variable": ""},
)
newnames = {"female_salary": "Women", "male_salary": "Men"}
fig_pay.for_each_trace(lambda t: t.update(name=newnames.get(t.name, t.name)))
fig_pay.update_layout(
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    legend=dict(orientation="h", y=-0.15)
)
fig_pay.show()

print("\\nGender Pay Gap (F vs M) by Classification:")
print(f"{'Year':>6} {'Class':>6} {'Women':>12} {'Men':>12} {'Gap F/H':>8}")
print("-" * 46)
for _, r in gk.iterrows():
    sign = "+" if r.gap_pct >= 0 else ""
    print(f"{int(r.year):>6} {r.classification:>6} {r.female_salary:>11,.0f}\\u20ac "
          f"{r.male_salary:>11,.0f}\\u20ac {sign}{r.gap_pct:>5.1f}%")
print("\\nNote: Positive = women earn more. All gaps < 1% — near pay parity across all levels.")
"""))

# ─────────────────────────────────────────────
# 4.5 GOVERNANCE KPIs SUMMARY
# ─────────────────────────────────────────────
cells.append(md("### 4.5 Governance KPIs — Summary"))

cells.append(code("""\
bg_by_yr = con.execute(
    "SELECT year, COUNT(*) AS grants, SUM(amount) AS total FROM governance_be_generous GROUP BY year ORDER BY year"
).df()
wc_tot   = con.execute(
    "SELECT SUM(count) AS actions, SUM(participants) AS participants FROM governance_we_care"
).fetchone()
bs_last  = con.execute(
    "SELECT * FROM governance_social_kpis ORDER BY year DESC LIMIT 1"
).df().iloc[0]

print("=" * 62)
print("  GOVERNANCE KPIs — CACEIS France")
print("=" * 62)

print("\\nKPI-5 | Be Generous (employee philanthropy program)")
for _, r in bg_by_yr.iterrows():
    avg = r.total / r.grants if r.grants > 0 else 0
    scope = "France" if r.year < 2025 else "Group (5 countries)"
    print(f"         {int(r.year)} [{scope}]: {int(r.grants):>2} grants | {r.total:>7,.0f} EUR | avg {avg:,.0f} EUR")

print(f"\\nKPI-6 | We Care QVCT Program (2025)")
print(f"         {int(wc_tot[0])} actions organised | {int(wc_tot[1])} employee participations")

print(f"\\nKPI-7 | Bilan Social France ({int(bs_last.year)})")
print(f"         Headcount:     {int(bs_last.headcount_fr):,} employees")
print(f"         Absenteeism:   {bs_last.absenteeism_pct:.1f}%")
print(f"         Part-time:     {bs_last.pct_part_time:.1f}%")
print(f"         Avg age:       {bs_last.avg_age:.1f} years")
print(f"         Avg seniority: {bs_last.avg_seniority:.1f} years")

print(f"\\nKPI-8 | Gender Pay Gap — France 2024")
print(f"         Max gap: < 1% across F–I classifications")
print(f"         Women in 2024 hires: 41.8% | Promotion rate: 19.95%")

train_growth = (6970388 - 5050609) / 5050609 * 100
print("\\n" + "=" * 62)
print("3 Key Governance Insights:")
print(f"  1. Be Generous: {int(bg_by_yr.iloc[-1]['grants'])} associations supported in 2025 —"
      " sustained philanthropic commitment")
print(f"  2. Training investment: +{train_growth:.0f}% (2021\\u21922023), reaching 5.54% of payroll")
print(f"  3. Gender pay equity: max gap <1% across all classifications (2023\\u20132024)")
"""))

# ═══════════════════════════════════════════════════════════════════
# PART 5 — EMPLOYEE SATISFACTION & ENGAGEMENT
# ═══════════════════════════════════════════════════════════════════
cells.append(md("""\
## Part 5 — Employee Satisfaction & Engagement

**Data sources:**
- IER 2021 (Indice d'Engagement Rationnel) — 3,004 respondents, Korn Ferry/Engage platform
- IMR 2022–2024 (Indice de Motivation Rationnel) — 3,020 / 3,460 / 5,531 respondents, Engage platform
- TI 2025 (Indice de Confiance) — 5,029 respondents, Projet Humain / Groupe Crédit Agricole platform
- Managers Survey April 2023 — 611 manager respondents (55% participation)

**Methodology note:** Survey framework changed three times (IER → IMR → TI), reflecting CACEIS's integration into
Groupe Crédit Agricole's "Projet Humain" programme. Scores represent % Favorable responses.
All headline indices show an upward trend 2021–2024 despite methodology changes.
"""))

# ─────────────────────────────────────────────
# 5.0 INGEST — HARDCODED FROM PDF EXTRACTION
# ─────────────────────────────────────────────
cells.append(code("""\
import pandas as pd, duckdb, plotly.express as px, plotly.graph_objects as go
from plotly.subplots import make_subplots

DB_PATH = (
    "c:/Users/pavel/Downloads/CACEIS Alberthon/"
    "caceis-data-provided/Sujet Alberthon/caceis_pipeline.duckdb"
)
con = duckdb.connect(DB_PATH)

# ── Headline survey scores by year ────────────────────────────────
# Sources: IER2021.pdf (text), IMR2022.pdf (text), IMR2023/2024 PNGs, TI2025 PNGs
# MY_COMPANY: IER2021=Engagement Groupe CA, IMR2022-2023=MON ENTREPRISE
# MYSELF:     IER2021=Engagement Entite, IMR2022-2023=MOI
satisfaction_scores = pd.DataFrame([
    {"year": 2021, "survey_type": "IER",
     "n_respondents": 3004, "response_rate_pct": None,
     "headline_score": 70,
     "score_company": 67, "score_myself": 72,
     "score_strategy": 67, "score_compliance": 78, "score_communication": 63},
    {"year": 2022, "survey_type": "IMR",
     "n_respondents": 3020, "response_rate_pct": None,
     "headline_score": 71,
     "score_company": 66, "score_myself": 77,
     "score_strategy": 69, "score_compliance": None, "score_communication": None},
    {"year": 2023, "survey_type": "IMR",
     "n_respondents": 3460, "response_rate_pct": 81.0,
     "headline_score": 76,
     "score_company": 73, "score_myself": 80,
     "score_strategy": None, "score_compliance": None, "score_communication": None},
    {"year": 2024, "survey_type": "IMR+TI",
     "n_respondents": 5531, "response_rate_pct": 85.0,
     "headline_score": 77,
     "score_company": None, "score_myself": None,
     "score_strategy": None, "score_compliance": None, "score_communication": None},
    {"year": 2025, "survey_type": "TI",
     "n_respondents": 5029, "response_rate_pct": 79.0,
     "headline_score": 77,
     "score_company": None, "score_myself": None,
     "score_strategy": None, "score_compliance": None, "score_communication": None},
])

# ── Managers survey practices (April 2023, N=611, 55% participation) ──
satisfaction_managers = pd.DataFrame([
    {"metric": "Give feedback daily / regularly",         "value_pct": 76, "category": "Management Practices"},
    {"metric": "Efficiently clarify roles with team",     "value_pct": 43, "category": "Management Practices"},
    {"metric": "Set regular meetings with team",          "value_pct": 51, "category": "Management Practices"},
    {"metric": "Set collective goals (monthly follow-up)", "value_pct": 46, "category": "Management Practices"},
    {"metric": "Use collective intelligence 2x+/year",    "value_pct": 50, "category": "Management Practices"},
    {"metric": "Reach management time target (<20% ops)", "value_pct": 14, "category": "Time Allocation"},
    {"metric": "Spend >50% time on operational tasks",    "value_pct": 43, "category": "Time Allocation"},
    {"metric": "Survey participation rate",               "value_pct": 55, "category": "Participation"},
])

con.execute("DROP TABLE IF EXISTS satisfaction_scores")
con.execute("CREATE TABLE satisfaction_scores AS SELECT * FROM satisfaction_scores")
con.execute("DROP TABLE IF EXISTS satisfaction_managers")
con.execute("CREATE TABLE satisfaction_managers AS SELECT * FROM satisfaction_managers")

print(f"  satisfaction_scores:   {len(satisfaction_scores)} rows")
print(f"  satisfaction_managers: {len(satisfaction_managers)} rows")
print("\\nSurvey data:")
print(satisfaction_scores[["year","survey_type","n_respondents","response_rate_pct","headline_score"]].to_string(index=False))
print("\\nDone - Employee Satisfaction data loaded.")
"""))

# ─────────────────────────────────────────────
# 5.1 HEADLINE ENGAGEMENT TREND
# ─────────────────────────────────────────────
cells.append(md("### 5.1 Engagement Headline Score — 2021–2025"))

cells.append(code("""\
ss = con.execute("SELECT * FROM satisfaction_scores ORDER BY year").df()

TEAL   = "#00897B"
BLUE   = "#1565C0"
ORANGE = "#E65100"

# Color mapping for survey type
type_colors = {"IER": TEAL, "IMR": BLUE, "IMR+TI": "#7B1FA2", "TI": ORANGE}

fig_trend = go.Figure()

# Background shading per methodology era
fig_trend.add_vrect(x0=2020.5, x1=2021.5, fillcolor=TEAL,   opacity=0.06, line_width=0)
fig_trend.add_vrect(x0=2021.5, x1=2024.5, fillcolor=BLUE,   opacity=0.06, line_width=0)
fig_trend.add_vrect(x0=2024.5, x1=2025.5, fillcolor=ORANGE, opacity=0.06, line_width=0)

# Methodology era labels
for x, label, color in [(2021, "IER era", TEAL), (2022.5, "IMR era", BLUE), (2025, "TI era", ORANGE)]:
    fig_trend.add_annotation(x=x, y=83, text=f"<i>{label}</i>",
                              showarrow=False, font=dict(size=10, color=color))

# Main trend line
fig_trend.add_trace(go.Scatter(
    x=ss["year"], y=ss["headline_score"],
    mode="lines+markers+text",
    text=ss["headline_score"].astype(str),
    textposition="top center",
    textfont=dict(size=13, color="#333"),
    line=dict(color=BLUE, width=3),
    marker=dict(
        size=14,
        color=[type_colors[t] for t in ss["survey_type"]],
        line=dict(color="white", width=2)
    ),
    name="Headline Score",
    hovertemplate="<b>%{x}</b><br>Score: %{y}%<extra></extra>"
))

# Annotate survey type & sample size
for _, r in ss.iterrows():
    fig_trend.add_annotation(
        x=r["year"], y=r["headline_score"] - 4,
        text=f"<i>{r['survey_type']} | N={int(r['n_respondents']):,}</i>",
        showarrow=False, font=dict(size=8.5, color="#666")
    )

fig_trend.update_layout(
    title=dict(
        text="<b>CACEIS Employee Engagement Headline Score (% Favorable)</b><br>"
             "<sup>Survey methodology: IER (2021) → IMR (2022–2024) → TI Indice de Confiance (2025)</sup>",
        x=0.02
    ),
    xaxis=dict(tickvals=[2021,2022,2023,2024,2025], title=""),
    yaxis=dict(range=[55, 90], title="% Favorable"),
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    showlegend=False,
    height=440,
)
fig_trend.show()

yoy = []
prev = None
for _, r in ss.iterrows():
    if prev is not None:
        chg = r["headline_score"] - prev["headline_score"]
        yoy.append(f"  {int(prev.year)}->{int(r.year)}: {'+' if chg>=0 else ''}{chg} pts ({r.survey_type})")
    prev = r

print("Year-on-year change (headline score):")
print("\\n".join(yoy))
print(f"\\nCumulative 2021-2025: +{ss.iloc[-1]['headline_score'] - ss.iloc[0]['headline_score']} pts")
"""))

# ─────────────────────────────────────────────
# 5.2 SUB-SCORES: COMPANY vs MYSELF
# ─────────────────────────────────────────────
cells.append(md("### 5.2 Sub-Scores: My Company vs Myself (2021–2023)"))

cells.append(code("""\
ss = con.execute("SELECT * FROM satisfaction_scores ORDER BY year").df()

# Sub-scores only available 2021-2023
sub = ss[ss["year"].isin([2021, 2022, 2023])].copy()

fig_sub = make_subplots(
    rows=1, cols=2,
    subplot_titles=("MY COMPANY sub-score", "MYSELF sub-score"),
    horizontal_spacing=0.12
)

BLUE   = "#1565C0"
ORANGE = "#E65100"

for col_idx, (col, color, label) in enumerate([
    ("score_company", BLUE,   "MY COMPANY"),
    ("score_myself",  ORANGE, "MYSELF"),
], start=1):
    vals = sub[col].dropna()
    years = sub.loc[sub[col].notna(), "year"]

    fig_sub.add_trace(go.Bar(
        x=years.tolist(), y=vals.tolist(),
        marker_color=color, name=label,
        text=[f"{int(v)}%" for v in vals],
        textposition="outside",
    ), row=1, col=col_idx)

    fig_sub.add_trace(go.Scatter(
        x=years.tolist(), y=vals.tolist(),
        mode="lines+markers",
        line=dict(color=color, width=2, dash="dot"),
        marker=dict(size=8),
        showlegend=False, name=label
    ), row=1, col=col_idx)

fig_sub.update_yaxes(range=[50, 90], title_text="% Favorable", row=1, col=1)
fig_sub.update_yaxes(range=[60, 90], row=1, col=2)
fig_sub.update_xaxes(tickvals=[2021, 2022, 2023])

fig_sub.update_layout(
    title_text="<b>Employee Survey Sub-Scores: Perception of Company vs Personal Engagement</b><br>"
               "<sup>IER 2021: MY COMPANY = Engagement Groupe CA | MYSELF = Engagement Entite</sup>",
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    showlegend=False, height=420,
)
fig_sub.show()

print("Sub-score trends (2021-2023):")
for _, r in sub.iterrows():
    print(f"  {int(r.year)}: Company={int(r.score_company) if pd.notna(r.score_company) else 'N/A':>3}% | "
          f"Myself={int(r.score_myself) if pd.notna(r.score_myself) else 'N/A':>3}%")

company_delta = sub.iloc[-1]["score_company"] - sub.iloc[0]["score_company"]
myself_delta  = sub.iloc[-1]["score_myself"]  - sub.iloc[0]["score_myself"]
print(f"\\nChange 2021-2023: Company: {'+' if company_delta>=0 else ''}{company_delta:.0f}pts | "
      f"Myself: {'+' if myself_delta>=0 else ''}{myself_delta:.0f}pts")
print("Insight: MYSELF score (+8pts) recovering faster than COMPANY perception (+6pts)")
"""))

# ─────────────────────────────────────────────
# 5.3 PARTICIPATION & REACH TREND
# ─────────────────────────────────────────────
cells.append(md("### 5.3 Survey Reach & Participation Rate"))

cells.append(code("""\
ss = con.execute("SELECT * FROM satisfaction_scores ORDER BY year").df()

TEAL = "#00897B"
BLUE = "#1565C0"

fig_reach = make_subplots(specs=[[{"secondary_y": True}]])

fig_reach.add_trace(go.Bar(
    x=ss["year"], y=ss["n_respondents"],
    name="Respondents (N)", marker_color=TEAL, opacity=0.8,
    text=ss["n_respondents"].map(lambda v: f"{int(v):,}"),
    textposition="outside",
), secondary_y=False)

# Response rate (only available 2023+)
ss_rr = ss.dropna(subset=["response_rate_pct"])
fig_reach.add_trace(go.Scatter(
    x=ss_rr["year"], y=ss_rr["response_rate_pct"],
    name="Response rate (%)", mode="lines+markers+text",
    text=ss_rr["response_rate_pct"].map(lambda v: f"{v:.0f}%"),
    textposition="top center",
    line=dict(color=BLUE, width=2.5),
    marker=dict(size=9),
), secondary_y=True)

fig_reach.update_yaxes(title_text="Number of Respondents", secondary_y=False, range=[0, 7200])
fig_reach.update_yaxes(title_text="Response Rate (%)", secondary_y=True,  range=[60, 100])
fig_reach.update_xaxes(tickvals=[2021, 2022, 2023, 2024, 2025])

fig_reach.update_layout(
    title=dict(
        text="<b>Survey Reach: Respondents & Response Rate</b><br>"
             "<sup>Strong uptick in 2024 (+60% vs 2022) reflects expanded CACEIS scope post-integration</sup>",
        x=0.02
    ),
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    legend=dict(orientation="h", y=-0.15),
    height=430,
)
fig_reach.show()
"""))

# ─────────────────────────────────────────────
# 5.4 MANAGERS SURVEY
# ─────────────────────────────────────────────
cells.append(md("### 5.4 Managers Survey — Practices & Time Allocation (April 2023)"))

cells.append(code("""\
mgr = con.execute("SELECT * FROM satisfaction_managers ORDER BY category, value_pct DESC").df()

CAT_COLORS = {
    "Management Practices": "#1565C0",
    "Time Allocation":      "#E65100",
    "Participation":        "#00897B",
}

mgr_plot = mgr[mgr["category"] != "Participation"].copy()
mgr_plot = mgr_plot.sort_values("value_pct")

fig_mgr = go.Figure()

for cat in mgr_plot["category"].unique():
    sub = mgr_plot[mgr_plot["category"] == cat]
    fig_mgr.add_trace(go.Bar(
        x=sub["value_pct"], y=sub["metric"],
        orientation="h",
        name=cat,
        marker_color=CAT_COLORS[cat],
        text=[f"{int(v)}%" for v in sub["value_pct"]],
        textposition="outside",
    ))

# Target line at 100%
fig_mgr.add_vline(x=80, line_dash="dash", line_color="grey",
                  annotation_text="80% target", annotation_position="top right")

fig_mgr.update_layout(
    title=dict(
        text="<b>CACEIS Managers — Self-Reported Practices (% applying each practice)</b><br>"
             "<sup>Managers Survey April 2023 | N=611 respondents (55% of managers)</sup>",
        x=0.02
    ),
    xaxis=dict(range=[0, 110], title="% of Managers"),
    barmode="group",
    plot_bgcolor="white", paper_bgcolor="white", font_family="Arial",
    legend=dict(orientation="h", y=-0.15),
    height=480,
)
fig_mgr.show()

print("Managers Survey — Key Findings:")
print(f"  Respondents:         611 managers (55% participation rate)")
print(f"  Countries covered:   11 (France 133, Luxembourg 167, Malaysia 94, Germany 48, ...)")
print(f"")
print(f"  STRENGTH: 76% give feedback daily or regularly")
print(f"  GAP:      Only 14% reach the target for management time (vs 20% non-mgmt ops)")
print(f"            43% spend >50% of time on non-management tasks (understaffing cited as #1 reason)")
print(f"  NOTE:     Malaysia and Latin countries score better on time allocation than France/LUX")
"""))

# ─────────────────────────────────────────────
# 5.5 SATISFACTION KPIs SUMMARY
# ─────────────────────────────────────────────
cells.append(md("### 5.5 Employee Satisfaction KPIs — Summary"))

cells.append(code("""\
ss  = con.execute("SELECT * FROM satisfaction_scores ORDER BY year").df()
mgr = con.execute("SELECT * FROM satisfaction_managers").df()

score_21 = int(ss.loc[ss.year==2021, "headline_score"].iloc[0])
score_25 = int(ss.loc[ss.year==2025, "headline_score"].iloc[0])
score_24 = int(ss.loc[ss.year==2024, "headline_score"].iloc[0])
n_2024   = int(ss.loc[ss.year==2024, "n_respondents"].iloc[0])
rr_2024  = float(ss.loc[ss.year==2024, "response_rate_pct"].iloc[0])
mgr_feedback = int(mgr.loc[mgr.metric.str.contains("feedback"), "value_pct"].iloc[0])
mgr_ops_time = int(mgr.loc[mgr.metric.str.contains("50%"), "value_pct"].iloc[0])

print("=" * 65)
print("  EMPLOYEE SATISFACTION KPIs — CACEIS Group")
print("=" * 65)

print(f"\\nKPI-9 | Engagement Headline Score (% Favorable)")
print(f"        2021 (IER): {score_21}%")
print(f"        2022 (IMR): 71%  (+1 vs 2021)")
print(f"        2023 (IMR): 76%  (+5 vs 2022)")
print(f"        2024 (IMR): {score_24}%  (+1 vs 2023) | N={n_2024:,} | {rr_2024:.0f}% response rate")
print(f"        2025 (TI):  {score_25}%  (stable, new Trust Index framework)")
print(f"        Cumulative: +{score_25 - score_21} pts over 4 years (2021-2025)")

print(f"\\nKPI-10 | Sub-score gaps (vs CA Group benchmarks, 2023)")
print(f"         IMR score:     -2* vs CASA Group | -4* vs Europe HQ Fin. Services")
print(f"         MY COMPANY:    -3* vs CASA Group")
print(f"         MYSELF:        -1  vs CASA Group")
print(f"         Trust Index 2024: -3* vs CA Group SA | -5* vs Europe HQ Fin. Services")

print(f"\\nKPI-11 | Managers Time Efficiency")
print(f"         {mgr_feedback}% give feedback daily/regularly  (target: >80%)")
print(f"         {mgr_ops_time}% spend >50% time on operational tasks (gap vs target)")
print(f"         Only 14% of managers reach the mgmt-time target (<20% ops)")
print(f"         Primary cause: understaffing & project workload (RIPA, HORIZON migration)")

print(f"\\nKPI-12 | Survey Reach")
print(f"         Respondents grew from 3,004 (2021) to 5,531 (2024) = +84%")
print(f"         Reflects CACEIS group expansion and improved survey engagement")

print("\\n" + "=" * 65)
print("3 Key Satisfaction Insights:")
print("  1. Sustained 7-point improvement in engagement 2021-2023, plateauing 2024-2025")
print("  2. MYSELF perception recovers faster than COMPANY — internal resilience")
print(f"  3. Manager time allocation remains a structural risk: {mgr_ops_time}% over-operational")
"""))

# ─────────────────────────────────────────────
# ASSEMBLE & WRITE
# ─────────────────────────────────────────────
nb.cells = cells

out = ("c:/Users/pavel/Downloads/CACEIS Alberthon/caceis-data-provided"
       "/Sujet Alberthon/CACEIS_Human_Capital_Analysis.ipynb")

with open(out, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Notebook written -> {out}")
print(f"Cells: {len(nb.cells)}")
