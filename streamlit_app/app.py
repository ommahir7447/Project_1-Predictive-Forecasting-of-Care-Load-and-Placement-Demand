import warnings

import streamlit as st

from core import inject_css, footer

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="UAC Forecast · Care Load Intelligence",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_css()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/insights:", url_path="dashboard"),
    st.Page("views/methodology.py", title="Methodology", icon=":material/schema:", url_path="methodology"),
    st.Page("views/results.py", title="Results", icon=":material/leaderboard:", url_path="results"),
    st.Page("views/about.py", title="About", icon=":material/person:", url_path="about"),
]

nav = st.navigation(pages, position="top")
nav.run()
footer()
