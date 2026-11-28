import streamlit as st

from core import ACCENT, ACCENT_2, LINKS, SUCCESS, WARN, cards, html, section

html(f"""
<div class="hero" style="padding:2.6rem 2.4rem">
  <div class="eyebrow">About the project</div>
  <h1 style="font-size:2.3rem">Built by Om Ahir</h1>
  <p class="lead">Data Science Intern at Unified Mentor Pvt. Ltd. (April – July 2026). This project was one of two
  end-to-end projects completed during the internship, from raw public data to a deployed forecasting app.</p>
  <div style="margin-top:1.5rem">
    <a class="btn btn-primary" href="{LINKS['github']}" target="_blank">View source on GitHub</a>
    <a class="btn btn-ghost" href="{LINKS['profile']}" target="_blank">More projects</a>
  </div>
</div>
""")

section("Tech stack", "Tools used")
groups = {
    "Language & data": ["Python", "Pandas", "NumPy"],
    "Modelling": ["Statsmodels", "ARIMA / SARIMA", "Holt-Winters", "Scikit-learn"],
    "Visualisation": ["Plotly", "Matplotlib", "Tableau"],
    "Delivery": ["Streamlit", "Streamlit Community Cloud", "Git & GitHub", "Google Colab"],
}
cols = st.columns(len(groups))
for col, (name, tools) in zip(cols, groups.items()):
    with col:
        html(f'<div class="card"><h4>{name}</h4><div style="margin-top:.6rem">'
             + "".join(f'<span class="tag">{t}</span>' for t in tools) + "</div></div>")

section("Deliverables", "What was produced")
cards([
    ("APP", "This web app", "Interactive forecasting dashboard with breach alerts and scenario analysis.", ACCENT),
    ("BI", "Tableau dashboard", "A packaged workbook for stakeholders who prefer BI tools.", ACCENT_2),
    ("DOC", "Research paper & summary", "An IEEE-style paper and a one-page executive summary of the findings.", SUCCESS),
    ("NB", "Reproducible notebook", "The full pipeline, from cleaning to evaluation, in a single notebook.", WARN),
])

section("Data source", "Public data, used responsibly")
html("""
<div class="callout">The dataset is public, aggregate daily data from the U.S. Department of Health and Human Services,
Office of Refugee Resettlement. It contains only daily counts, with no personal information about any child.
This is an educational project and is not affiliated with or endorsed by HHS.</div>
""")
