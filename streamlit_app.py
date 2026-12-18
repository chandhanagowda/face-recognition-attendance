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
    from app.dashboard import ui
    from app.dashboard.pages import ICONS, PAGES
except AppError as exc:
    st.error(str(exc))
    st.stop()

ui.inject_css()
with st.sidebar:
    ui.sidebar_brand()
    names = list(PAGES)
    wanted = st.query_params.get("page")        # e.g. ?page=Attendance opens that section
    page = st.radio("Section", names, index=names.index(wanted) if wanted in names else 0,
                    format_func=lambda n: f":material/{ICONS[n]}: {n}", label_visibility="collapsed")
    ui.sidebar_footer()

try:
    PAGES[page]()
except AppError as exc:
    st.error(str(exc))
except SQLAlchemyError as exc:
    logger.exception("Database error on page %s", page)
    st.error(f"Database error ({exc.__class__.__name__}). Another program may be using the database file; "
             "details are in the terminal.")
