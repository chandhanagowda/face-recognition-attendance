"""AI Face Recognition and Secure Attendance System: Streamlit dashboard (Phase 12).

Run:  streamlit run streamlit_app.py
"""
import app  # noqa: F401  (sets TensorFlow environment options before anything loads it)
import streamlit as st

from app.dashboard.pages import PAGES

st.set_page_config(page_title="Face Attendance", page_icon=":material/face:", layout="wide")

with st.sidebar:
    st.header("Face Attendance")
    page = st.radio("Section", list(PAGES), label_visibility="collapsed")
    st.caption("Basic liveness check, not production-grade anti-spoofing.")

PAGES[page]()
