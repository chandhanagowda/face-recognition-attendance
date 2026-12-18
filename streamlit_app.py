"""AI Face Recognition and Secure Attendance System: Streamlit dashboard (Phase 12).

Run:  streamlit run streamlit_app.py

Errors (Phase 13): expected problems (bad setting, no camera, model download failed,
old database file) are shown as a short message in the page; database errors are
shown briefly and logged in full in the terminal.
"""
import logging

import app  # noqa: F401  (sets TensorFlow environment options before anything loads it)
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from app.errors import AppError, configure_logging

st.set_page_config(page_title="Face Attendance", page_icon=":material/face:", layout="wide")
logger = logging.getLogger("dashboard")

try:
    configure_logging()                       # loads (and checks) the settings
    from app.dashboard.pages import PAGES
except AppError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Face Attendance")
    names = list(PAGES)
    wanted = st.query_params.get("page")        # e.g. ?page=Attendance opens that section
    page = st.radio("Section", names, index=names.index(wanted) if wanted in names else 0,
                    label_visibility="collapsed")
    st.caption("Basic liveness check, not production-grade anti-spoofing.")

try:
    PAGES[page]()
except AppError as exc:
    st.error(str(exc))
except SQLAlchemyError as exc:
    logger.exception("Database error on page %s", page)
    st.error(f"Database error ({exc.__class__.__name__}). Another program may be using the database file; "
             "details are in the terminal.")
