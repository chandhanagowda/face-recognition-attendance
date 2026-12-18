"""Objects shared by every page and every rerun.

Streamlit re-runs the whole script on each click. Loading the face models takes several
seconds, so they are created once (st.cache_resource) and reused. The models are
imported only when a camera page first needs them, so the other pages open instantly.
"""
from __future__ import annotations

import streamlit as st

from app.database.database import Database


@st.cache_resource(show_spinner=False)
def get_database() -> Database:
    return Database()


@st.cache_resource(show_spinner="Loading face models (first time only)...")
def get_pipeline():
    from app.services.face_pipeline import FacePipeline

    return FacePipeline()
