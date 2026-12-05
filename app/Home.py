"""Entry point and navigation. Run from the project root:  streamlit run app/Home.py"""
import streamlit as st
import utils

st.set_page_config(page_title="Public vs Private GenAI", page_icon=":material/shield_lock:", layout="wide",
                   initial_sidebar_state="collapsed")
utils.inject_css()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/how.py", title="How It Works", icon=":material/account_tree:"),
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/monitoring:"),
    st.Page("views/explorer.py", title="Query Explorer", icon=":material/table_view:"),
    st.Page("views/cost.py", title="Cost Calculator", icon=":material/payments:"),
    st.Page("views/advisor.py", title="Deployment Advisor", icon=":material/explore:"),
    st.Page("views/live.py", title="Live Comparison", icon=":material/forum:"),
]
utils.PAGES[:] = pages
try:
    nav = st.navigation(pages, position="top")          # top navigation bar (Streamlit 1.46+)
except TypeError:
    nav = st.navigation(pages)                          # older versions: sidebar navigation
nav.run()
