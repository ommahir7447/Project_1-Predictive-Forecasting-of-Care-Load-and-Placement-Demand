import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import (ACCENT, ACCENT_2, ALL_MODELS, CHART_CONFIG, DANGER, DEFAULT_THRESHOLD, MODEL_COLORS, SUCCESS, WARN,
                  callout, html, load_data, model_metrics, panel_title, rgba, stats, style_fig, surge_lead_times)

hist, fc = load_data()

# ── Controls (sidebar) ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Dashboard controls")
    horizon = st.select_slider("Forecast horizon (days)", options=[7, 14, 30, 60], value=30)
    capacity = st.number_input("Capacity threshold (children)", min_value=1000, max_value=15000,
                               value=DEFAULT_THRESHOLD, step=50,
                               help="Default is the 95th percentile of the test period.")
    selected = st.multiselect("Models", ALL_MODELS, default=["Naïve Persistence", "ARIMA", "Holt-Winters", "Random Forest"])
    st.divider()
    show_ci = st.toggle("Show ± uncertainty band", value=False,
                        help="An illustrative ± percentage band, not a statistical prediction interval.")
    ci_pct = st.slider("Band width (± %)", 1, 15, 5, disabled=not show_ci)

html(f"""
<div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:1rem;margin-bottom:.5rem">
  <div><div class="eyebrow">Interactive dashboard</div>
  <h1 class="sec-title" style="font-size:2.1rem;margin:0">Care load forecast</h1></div>
  <div class="muted" style="font-size:.85rem">Test period {fc['date'].min():%d %b %Y} – {fc['date'].max():%d %b %Y} · use the sidebar to change settings</div>
</div>
""")

if not selected:
    callout("Select at least one model in the sidebar to see forecasts.", WARN)
    st.stop()

sub = fc[fc["model"].isin(selected) & (fc["horizon_day"] <= horizon)].copy()
metrics = model_metrics(fc, horizon, selected)
best = metrics.iloc[0]
breach_days = sub[sub["predicted"] > capacity].groupby("model")["date"].nunique()
actual_breach = int((sub.drop_duplicates("date")["actual"] > capacity).sum())

stats([
    ("Best model", best["Model"], f"Lowest RMSE over {horizon} days", MODEL_COLORS.get(best["Model"], ACCENT)),
    ("Best accuracy", f"{best['Accuracy %']:.2f}%", f"RMSE {best['RMSE']:.1f} children", SUCCESS),
    ("Actual breach days", f"{actual_breach}", f"Days above {capacity:,} in this window", DANGER),
    ("Models predicting a breach", f"{int((breach_days > 0).sum())} / {len(selected)}", "At the chosen threshold", WARN),
])

tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Flows", "Model comparison", "Scenarios"])

# ── Forecast ─────────────────────────────────────────────────────────────────
with tab1:
    left, right = st.columns([3.2, 1])
    with left:
        fig = go.Figure()
        test_start = sub["date"].min()
        pre = hist[hist["date"] < test_start].tail(90)
        fig.add_trace(go.Scatter(x=pre["date"], y=pre["hhs_care"], name="History",
                                 line=dict(color="#475569", width=1.6), hovertemplate="History %{y:,.0f}<extra></extra>"))
        act = sub.drop_duplicates("date").sort_values("date")
        fig.add_trace(go.Scatter(x=act["date"], y=act["actual"], name="Actual",
                                 line=dict(color="#e6eaf2", width=2.2), hovertemplate="Actual %{y:,.0f}<extra></extra>"))
        for model in selected:
            m = sub[sub["model"] == model].sort_values("date")
            color = MODEL_COLORS.get(model, ACCENT)
            if show_ci:
                band = m["predicted"] * ci_pct / 100
                fig.add_trace(go.Scatter(
                    x=pd.concat([m["date"], m["date"][::-1]]),
                    y=pd.concat([m["predicted"] + band, (m["predicted"] - band)[::-1]]),
                    fill="toself", fillcolor=rgba(color, 0.08), line=dict(width=0),
                    hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=m["date"], y=m["predicted"], name=model,
                                     line=dict(color=color, width=2, dash="dot" if model == "Naïve Persistence" else "solid"),
                                     hovertemplate=f"{model} %{{y:,.0f}}<extra></extra>"))
        fig.add_hline(y=capacity, line_dash="dash", line_color=rgba(DANGER, 0.7),
                      annotation_text=f"Threshold {capacity:,}", annotation_font_color=DANGER, annotation_position="top left")
        fig.add_vline(x=test_start, line_color=rgba(ACCENT_2, 0.5), line_dash="dot")
        style_fig(fig, f"Children in HHS care: last 90 days of history and {horizon}-day forecast", height=480)
        st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

    with right:
        panel_title("Breach alerts")
        for model in selected:
            n = int(breach_days.get(model, 0))
            color = DANGER if n else SUCCESS
            html(f'<div class="alert-row" style="--c:{MODEL_COLORS.get(model, ACCENT)}">'
                 f'<span>{model}</span><b style="color:{color}">{n}</b></div>')
        html('<div class="muted" style="font-size:.78rem;margin-top:.4rem">Forecast days above the threshold.</div>')

# ── Flows ────────────────────────────────────────────────────────────────────
with tab2:
    window = st.radio("Window", ["Last 90 days", "Last 365 days", "All"], horizontal=True, label_visibility="collapsed")
    n = {"Last 90 days": 90, "Last 365 days": 365}.get(window)
    h = hist.tail(n) if n else hist
    c1, c2 = st.columns(2)
    with c1:
        f = go.Figure()
        f.add_trace(go.Bar(x=h["date"], y=h["transferred"], name="Transferred into HHS", marker_color=rgba(ACCENT, 0.7)))
        f.add_trace(go.Bar(x=h["date"], y=-h["discharged"], name="Discharged from HHS", marker_color=rgba(SUCCESS, 0.7),
                           customdata=h["discharged"], hovertemplate="Discharged %{customdata:,.0f}<extra></extra>"))
        style_fig(f, "Daily intake vs discharges", height=360)
        f.update_layout(barmode="relative", bargap=0.1)
        st.plotly_chart(f, use_container_width=True, config=CHART_CONFIG)
    with c2:
        f = go.Figure()
        f.add_trace(go.Bar(x=h["date"], y=h["net_flow"], name="Net flow",
                           marker_color=[rgba(DANGER, 0.75) if v > 0 else rgba(SUCCESS, 0.75) for v in h["net_flow"]],
                           hovertemplate="Net flow %{y:+,.0f}<extra></extra>"))
        f.add_trace(go.Scatter(x=h["date"], y=h["net_flow_rollmean7"], name="7-day average", line=dict(color=WARN, width=2)))
        style_fig(f, "Net flow (transfers − discharges)", height=360)
        st.plotly_chart(f, use_container_width=True, config=CHART_CONFIG)
    callout("<b>Why net flow matters:</b> when transfers into care exceed discharges for several days in a row, "
            "care load rises. A sustained positive 7-day average is an early signal of a coming surge.", ACCENT)

# ── Model comparison ─────────────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        panel_title(f"Metrics over {horizon} days")
        st.dataframe(
            metrics, hide_index=True, use_container_width=True,
            column_config={
                "Accuracy %": st.column_config.ProgressColumn("Accuracy %", format="%.2f", min_value=0, max_value=100),
                "MAE": st.column_config.NumberColumn(format="%.1f"),
                "RMSE": st.column_config.NumberColumn(format="%.2f"),
                "MAPE %": st.column_config.NumberColumn(format="%.2f"),
                "R²": st.column_config.NumberColumn(format="%.3f"),
            },
        )
    with c2:
        panel_title("Error distribution")
        f = go.Figure()
        for model in selected:
            m = sub[sub["model"] == model]
            f.add_trace(go.Box(y=m["predicted"] - m["actual"], name=model, marker_color=MODEL_COLORS.get(model, ACCENT),
                               boxmean=True))
        style_fig(f, height=320)
        f.update_layout(showlegend=False, hovermode="closest", yaxis_title="Predicted − actual")
        st.plotly_chart(f, use_container_width=True, config=CHART_CONFIG)

    panel_title("Actual vs predicted, one model")
    pick = st.selectbox("Model", selected, label_visibility="collapsed")
    m = sub[sub["model"] == pick].sort_values("date")
    color = MODEL_COLORS.get(pick, ACCENT)
    f = go.Figure()
    f.add_trace(go.Scatter(x=m["date"], y=m["actual"], name="Actual", line=dict(color="#e6eaf2", width=2)))
    f.add_trace(go.Scatter(x=m["date"], y=m["predicted"], name="Predicted", line=dict(color=color, width=2, dash="dash"),
                           fill="tonexty", fillcolor=rgba(color, 0.12)))
    style_fig(f, f"{pick}: shaded area is the forecast error", height=360)
    st.plotly_chart(f, use_container_width=True, config=CHART_CONFIG)

# ── Scenarios ────────────────────────────────────────────────────────────────
with tab4:
    panel_title("How error grows with the horizon")
    rows = []
    for hz in (7, 14, 30, 60, 213):
        mm = model_metrics(fc, hz, selected)
        mm["Horizon"] = hz
        rows.append(mm)
    grow = pd.concat(rows)
    f = go.Figure()
    for model in selected:
        g = grow[grow["Model"] == model]
        f.add_trace(go.Scatter(x=g["Horizon"], y=g["RMSE"], name=model, mode="lines+markers",
                               line=dict(color=MODEL_COLORS.get(model, ACCENT), width=2.2), marker=dict(size=8)))
    style_fig(f, "RMSE by forecast horizon (log scale)", height=400)
    f.update_xaxes(type="category", title="Horizon (days)")
    f.update_yaxes(type="log", title="RMSE")
    st.plotly_chart(f, use_container_width=True, config=CHART_CONFIG)

    panel_title(f"Surge lead time at {capacity:,} children")
    surge = surge_lead_times(fc[fc["model"].isin(selected)], capacity)
    if surge["Actual breach"].isna().all():
        callout(f"Care load never went above {capacity:,} during the test period. Lower the threshold to test early warnings.", WARN)
    else:
        show = surge.copy()
        show["Predicted breach"] = show["Predicted breach"].dt.strftime("%d %b %Y").fillna("Never")
        show["Actual breach"] = show["Actual breach"].dt.strftime("%d %b %Y")
        st.dataframe(show, hide_index=True, use_container_width=True,
                     column_config={"Lead time (days)": st.column_config.NumberColumn(format="%+d")})
        html('<div class="muted" style="font-size:.8rem">Positive lead time = the model warned before the real breach. '
             '"Days flagged" counts all test days the model predicted above the threshold; a high count means many false alarms.</div>')
