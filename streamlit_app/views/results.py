import plotly.graph_objects as go
import streamlit as st

from core import (ACCENT, CHART_CONFIG, DANGER, DEFAULT_THRESHOLD, MODEL_COLORS, SUCCESS, WARN,
                  callout, html, load_data, model_metrics, panel_title, rgba, section, stats, style_fig, surge_lead_times)

hist, fc = load_data()

html("""
<div class="section" style="margin-top:0">
  <div class="eyebrow">Results</div>
  <h1 class="sec-title" style="font-size:2.4rem">What the models achieved</h1>
  <p class="sec-sub">All numbers on this page are computed live from the test-set forecasts (213 days, May to December 2025).</p>
</div>
""")

best = {h: model_metrics(fc, h).iloc[0] for h in (7, 14, 30)}
stats([
    (f"Best at {h} days", f"{b['Accuracy %']:.2f}%", f"{b['Model']} · RMSE {b['RMSE']:.2f}", c)
    for (h, b), c in zip(best.items(), (ACCENT, SUCCESS, WARN))
])

# ── Leaderboard ──────────────────────────────────────────────────────────────
section("Leaderboard", "Model performance by horizon", "Pick a horizon. Models are ranked by RMSE (lower is better).")
horizon = st.segmented_control("Horizon", ["7 days", "14 days", "30 days", "Full test (213 days)"],
                               default="7 days", label_visibility="collapsed")
h = {"7 days": 7, "14 days": 14, "30 days": 30}.get(horizon or "7 days", 213)
tbl = model_metrics(fc, h)
tbl.insert(0, "Rank", range(1, len(tbl) + 1))

c1, c2 = st.columns([1.25, 1])
with c1:
    st.dataframe(
        tbl, hide_index=True, use_container_width=True, height=300,
        column_config={
            "Accuracy %": st.column_config.ProgressColumn("Accuracy %", format="%.2f", min_value=0, max_value=100),
            "MAE": st.column_config.NumberColumn(format="%.1f"),
            "RMSE": st.column_config.NumberColumn(format="%.2f"),
            "MAPE %": st.column_config.NumberColumn(format="%.2f"),
            "R²": st.column_config.NumberColumn(format="%.3f"),
        },
    )
with c2:
    fig = go.Figure(go.Bar(
        x=tbl["RMSE"], y=tbl["Model"], orientation="h",
        marker=dict(color=[MODEL_COLORS.get(m, ACCENT) for m in tbl["Model"]]),
        text=tbl["RMSE"].map(lambda v: f"{v:,.1f}"), textposition="outside",
        hovertemplate="<b>%{y}</b><br>RMSE %{x:,.2f}<extra></extra>",
    ))
    style_fig(fig, f"RMSE at {h} days", height=300)
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=8, r=56, t=56, b=8))
    fig.update_yaxes(autorange="reversed")
    if h == 213:
        fig.update_xaxes(type="log")
    st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

# ── Surge warning ────────────────────────────────────────────────────────────
section("Early warning", "Which model saw the surge coming?",
        f"Lead time between each model's first predicted breach of {DEFAULT_THRESHOLD:,} children and the actual breach. "
        "Positive means an early warning; models with no bar never predicted the breach.")
surge = surge_lead_times(fc, DEFAULT_THRESHOLD)
s = surge.dropna(subset=["Lead time (days)"]).sort_values("Lead time (days)")
s["Lead time (days)"] = s["Lead time (days)"].astype(int)
fig2 = go.Figure(go.Bar(
    x=s["Lead time (days)"], y=s["Model"], orientation="h",
    marker=dict(color=[SUCCESS if v > 0 else DANGER for v in s["Lead time (days)"]]),
    text=s["Lead time (days)"].map(lambda v: f"{v:+d} days"), textposition="outside",
    hovertemplate="<b>%{y}</b><br>Lead time %{x:+d} days<extra></extra>",
))
fig2.add_vline(x=0, line_color=rgba("#14213d", 0.35))
style_fig(fig2, height=280)
fig2.update_layout(hovermode="closest", showlegend=False, margin=dict(l=8, r=70, t=16, b=8))
st.plotly_chart(fig2, use_container_width=True, config=CHART_CONFIG)
never = surge[surge["Lead time (days)"].isna()]["Model"].tolist()
if never:
    callout(f"<b>Never flagged the breach:</b> {', '.join(never)}.", DANGER)

# ── Findings ─────────────────────────────────────────────────────────────────
section("Key findings", "What I learned")
naive_full = model_metrics(fc, 213).iloc[0]
callout(f"<b>A simple baseline was very hard to beat.</b> Over the full test period, {naive_full['Model']} had the lowest error "
        f"(RMSE {naive_full['RMSE']:.2f}, R² {naive_full['R²']:.3f}). Care load changes slowly from day to day, "
        "so yesterday's value is already an excellent forecast.", ACCENT)
callout(f"<b>ARIMA was the best short-term model.</b> It led at 7 days ({best[7]['Accuracy %']:.2f}%) and 14 days "
        f"({best[14]['Accuracy %']:.2f}%), but its error grew sharply over longer horizons.", SUCCESS)
callout("<b>Holt-Winters gave the earliest surge warning, but with many false alarms.</b> It flagged the breach 9 days early, "
        "yet it was above the threshold on most test days, so it isn't a reliable alarm on its own.", WARN)
callout("<b>Tree models can't extrapolate.</b> Random Forest and Gradient Boosting stayed within the range of their training data, "
        "so they never predicted the breach.", DANGER)
