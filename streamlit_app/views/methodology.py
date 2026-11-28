import streamlit as st

from core import ACCENT, ACCENT_2, DANGER, SUCCESS, WARN, callout, cards, html, section, steps

html("""
<div class="section" style="margin-top:0">
  <div class="eyebrow">Methodology</div>
  <h1 class="sec-title" style="font-size:2.4rem">How the forecasts were built</h1>
  <p class="sec-sub">A leakage-safe pipeline: clean the data, engineer time-series features, split by date,
  then benchmark seven models at several horizons using both accuracy and operational metrics.</p>
</div>
""")

section("Pipeline", "Seven steps from raw CSV to dashboard")
steps([
    ("Data cleaning", "Removed 450 blank rows, converted values such as \"8,029\" from text to numbers, parsed dates, "
     "and checked for duplicates and outliers with the IQR method."),
    ("Gap filling", "Reindexed to a full calendar of 1,075 days. Point-in-time counts (children in care, in custody) were "
     "forward-filled; daily movements (transfers, discharges) were linearly interpolated."),
    ("Feature engineering", "Built 26 features: lags of 1, 7 and 14 days, 7- and 14-day rolling mean and standard deviation, "
     "net flow (transfers minus discharges), and calendar flags."),
    ("Decomposition", "Additive seasonal decomposition (period 30) showed a dominant trend and weak seasonality, "
     "which explains why persistence-style models do well."),
    ("Chronological split", "80/20 split by date (848 training days, 213 test days), with no shuffling so the future never leaks into training."),
    ("Walk-forward validation", "Train on the past, forecast the next 7 days, then slide the window forward. This mimics how the model would be used in practice."),
    ("Evaluation and delivery", "Scored every model at 7, 14 and 30 days on MAE, RMSE, MAPE and R², plus surge lead time and breach rate. "
     "Results are delivered in this app and a Tableau dashboard."),
])

section("Models", "Seven models across three families",
        "Every model is compared against a naïve baseline. A model only earns its complexity if it beats \"tomorrow equals today\".")
cards([
    ("NP", "Naïve Persistence", "Baseline. Tomorrow's value equals today's value.", DANGER),
    ("MA", "Moving Average (7-day)", "Baseline. The average of the last seven days.", WARN),
    ("AR", "ARIMA (2,1,2)", "Statistical. Autoregressive terms, first differencing and moving-average error terms.", ACCENT),
    ("SA", "SARIMA (1,1,1)(1,1,1,7)", "Statistical. ARIMA plus a weekly seasonal component.", "#c084fc"),
    ("HW", "Holt-Winters", "Statistical. Additive exponential smoothing of level, trend and weekly seasonality.", ACCENT_2),
    ("RF", "Random Forest", "Machine learning. 300 trees, depth 10, trained on the 26 engineered features.", SUCCESS),
    ("GB", "Gradient Boosting", "Machine learning. 300 trees, learning rate 0.05, depth 5.", "#facc15"),
])

section("Metrics", "Measuring what matters to planners")
c1, c2 = st.columns(2)
with c1:
    callout("<b>MAE</b>: average absolute error, in children.", ACCENT)
    callout("<b>RMSE</b>: like MAE but punishes large misses more. Used to rank models.", ACCENT)
    callout("<b>MAPE</b>: error as a percentage. Accuracy is shown as 100 − MAPE.", ACCENT)
    callout("<b>R²</b>: share of the variation in care load the model explains.", ACCENT)
with c2:
    callout("<b>Surge lead time</b>: days between a model's first predicted breach and the actual breach. Positive means early warning.", WARN)
    callout("<b>Breach rate</b>: share of forecast days above the capacity threshold.", WARN)
    callout("<b>Capacity threshold</b>: official capacity isn't public, so the 95th percentile of the test period (2,511) is used as a stand-in. You can change it in the dashboard.", WARN)
    callout("<b>Robustness</b>: how much error grows from the 7-day to the 30-day horizon.", WARN)

section("Limitations", "What to keep in mind")
cards([
    ("L1", "Proxy threshold", "The capacity threshold is a statistical stand-in, not an official figure.", WARN),
    ("L2", "Hand-set ARIMA orders", "Orders were chosen manually; automated order selection is future work.", WARN),
    ("L3", "Uncertainty bands", "The dashboard's bands are a simple ± percentage for illustration, not statistical prediction intervals.", WARN),
])
