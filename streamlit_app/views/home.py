import plotly.graph_objects as go
import streamlit as st

from core import (ACCENT, ACCENT_2, CHART_CONFIG, DANGER, DEFAULT_THRESHOLD, LINKS, SUCCESS, WARN,
                  cards, html, load_data, model_metrics, rgba, section, stats, style_fig, surge_lead_times)

hist, fc = load_data()
m7 = model_metrics(fc, 7)
best7 = m7.iloc[0]
surge = surge_lead_times(fc, DEFAULT_THRESHOLD)
early = surge.dropna(subset=["Lead time (days)"]).sort_values("Lead time (days)", ascending=False).iloc[0]

# ── Hero ─────────────────────────────────────────────────────────────────────
html(f"""
<div class="hero">
  <div class="pill"><span class="dot"></span>Data Science Internship Project · 2026</div>
  <h1>Forecast shelter demand <span class="grad">before the surge arrives</span></h1>
  <p class="lead">A forecasting platform for the HHS Unaccompanied Children Program. It predicts how many children
  will be in care 7, 14 and 30 days ahead, so capacity can be planned proactively instead of reactively.</p>
  <div class="hero-meta">
    <span><b>{hist['date'].min():%b %Y} – {hist['date'].max():%b %Y}</b> daily data</span>
    <span><b>7</b> forecasting models</span>
    <span><b>3</b> forecast horizons</span>
    <span><b>Walk-forward</b> validation</span>
  </div>
</div>
""")

c1, c2, c3, _ = st.columns([1.4, 1.25, 1.1, 1.9])
c1.page_link("views/dashboard.py", label="Open the dashboard", icon=":material/arrow_forward:")
c2.page_link("views/results.py", label="See the results", icon=":material/leaderboard:")
c3.page_link(LINKS["github"], label="Source code", icon=":material/code:")

stats([
    ("Days analysed", f"{len(hist):,}", "Full calendar after gap filling", ACCENT),
    ("Best 7-day accuracy", f"{best7['Accuracy %']:.2f}%", f"{best7['Model']} · RMSE {best7['RMSE']:.1f}", SUCCESS),
    ("Earliest surge warning", f"+{int(early['Lead time (days)'])} days",
     f"{early['Model']} at {DEFAULT_THRESHOLD:,} children", WARN),
    ("Models benchmarked", "7", "Baselines, statistical and ML", ACCENT_2),
])

# ── Problem ──────────────────────────────────────────────────────────────────
section("The challenge", "Capacity planning was reactive",
        "Shelter beds, staff and placements were planned with manual spreadsheet projections, "
        "so surges were only handled after they arrived. That leads to overcrowding and rushed decisions.")
cards([
    ("01", "Surges arrive with little notice", "Daily care load can climb quickly. Without a forward view, capacity is added late.", DANGER),
    ("02", "Messy public data", "450 blank rows, numbers stored as text, and 355 missing reporting days had to be repaired first.", WARN),
    ("03", "No single right model", "Short-term staffing and 30-day budgeting need different horizons, so models were compared at each one.", ACCENT),
])

# ── Preview chart ────────────────────────────────────────────────────────────
section("The data", "Three years of daily care load",
        "Children in HHS care each day. The dashed line is the capacity threshold used for surge alerts "
        "(95th percentile of the test period).")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["date"], y=hist["hhs_care"], name="Children in HHS care",
                         line=dict(color=ACCENT, width=2), fill="tozeroy", fillcolor=rgba(ACCENT, 0.08),
                         hovertemplate="%{y:,.0f} children<extra></extra>"))
fig.add_hline(y=DEFAULT_THRESHOLD, line_dash="dash", line_color=rgba(DANGER, 0.7),
              annotation_text=f"Threshold {DEFAULT_THRESHOLD:,}", annotation_font_color=DANGER)
test_start = fc["date"].min()
fig.add_vrect(x0=test_start, x1=fc["date"].max(), fillcolor=rgba(ACCENT_2, 0.06), line_width=0,
              annotation_text="Test period", annotation_position="top left", annotation_font_color=ACCENT_2)
style_fig(fig, height=380)
fig.update_layout(showlegend=False)
st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

# ── Features ─────────────────────────────────────────────────────────────────
section("What it does", "From raw records to decisions",
        "The platform turns a public dataset into forecasts, accuracy scores and early-warning signals that a planner can act on.")
cards([
    ("FC", "Multi-horizon forecasts", "Compare 7 models side by side at 7, 14, 30 and 60 days, with optional uncertainty bands.", ACCENT),
    ("AL", "Capacity breach alerts", "Set any capacity threshold and see which models predict a breach, and how early.", DANGER),
    ("MC", "Model comparison", "MAE, RMSE, MAPE and R² for every model, plus a deep-dive of actual vs predicted.", SUCCESS),
    ("SC", "Scenario analysis", "See how error grows with the horizon and which model wins at each one.", WARN),
    ("DF", "Flow analysis", "Track daily discharges and net flow, the early signal that care load is about to rise.", ACCENT_2),
    ("HN", "Honest benchmarking", "Every model is measured against a naïve baseline, which turned out to be very hard to beat.", "#1d4ed8"),
])
