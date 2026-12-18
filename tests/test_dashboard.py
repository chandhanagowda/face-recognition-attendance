"""Phase 12 tests: the Streamlit dashboard, run headless with Streamlit's AppTest.

Every test uses a temporary database. The camera is never opened: camera pages are
checked with the camera toggle off; the camera loop itself is covered by the
recognition/registration service tests.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app.database.database as database_module
from app.config import settings
from app.database import repository
from app.database.database import Database
from app.services.report_service import attendance_rows, decision_rows, recognition_log_rows

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def db(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'dashboard.db').as_posix()}"
    monkeypatch.setattr(database_module, "settings", replace(settings, database_url=url))
    st.cache_resource.clear()            # the app caches its Database: start fresh per test
    database = Database(url)
    yield database
    st.cache_resource.clear()


@pytest.fixture
def filled(db):
    now = datetime.now(timezone.utc)
    with db.session() as s:
        repository.create_user(s, name="Asha", email="asha@example.com", employee_id="EMP001",
                               embedding=np.array([1, 0, 0], np.float32), model_name="fake", samples=[])
        repository.create_user(s, name="Ravi", email="ravi@example.com", employee_id="EMP002",
                               embedding=np.array([0, 1, 0], np.float32), model_name="fake", samples=[])
        repository.add_attendance(s, user_id=1, name="Asha", timestamp=now, similarity=0.93)
        repository.add_attendance(s, user_id=2, name="Ravi", timestamp=now - timedelta(days=3), similarity=0.88)
        repository.add_recognition_log(s, user_id=1, timestamp=now, similarity=0.93, result="known")
        repository.add_recognition_log(s, user_id=None, timestamp=now, similarity=0.31, result="unknown")
        repository.add_recognition_log(s, user_id=2, timestamp=now, similarity=0.9, result="liveness_failed")
    return db


def open_page(name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    if name != "Dashboard":
        at.sidebar.radio[0].set_value(name).run()
    assert not at.exception, at.exception
    return at


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


# ---- every section opens ------------------------------------------------------------------------------

@pytest.mark.parametrize("page", ["Dashboard", "Registration", "Recognition", "Attendance", "Recognition Logs"])
def test_every_section_opens_on_an_empty_database(db, page):
    at = open_page(page)
    assert at.title[0].value == page


def test_sidebar_lists_the_five_sections(db):
    at = open_page("Dashboard")
    assert list(at.sidebar.radio[0].options) == ["Dashboard", "Registration", "Recognition", "Attendance",
                                                 "Recognition Logs"]


# ---- Dashboard ----------------------------------------------------------------------------------------

def test_dashboard_numbers(filled):
    at = open_page("Dashboard")
    assert metric(at, "Registered users") == "2"
    assert metric(at, "Today's attendance") == "1 / 2"
    assert metric(at, "Recognized") == "1"
    assert metric(at, "Unknown detections") == "1"
    assert any("liveness check" in w.value for w in at.warning)
    assert any("Ravi" in c.value for c in at.caption)               # not yet marked today


# ---- Registration -------------------------------------------------------------------------------------

def test_registration_rejects_invalid_details_without_opening_camera(db):
    at = open_page("Registration")
    at.text_input[0].input("Asha")
    at.text_input[1].input("not-an-email")
    at.text_input[2].input("EMP001")
    at.button[0].click().run()
    assert at.error and "email" in at.error[0].value.lower()
    assert "registering" not in at.session_state


def test_registration_lists_users(filled):
    at = open_page("Registration")
    names = list(at.dataframe[0].value["Name"])
    assert names == ["Asha", "Ravi"]


# ---- Recognition --------------------------------------------------------------------------------------

def test_recognition_waits_for_camera_toggle(db):
    at = open_page("Recognition")
    assert at.toggle[0].label == "Run camera" and at.toggle[0].value is False
    assert any("Turn on the camera" in i.value for i in at.info)
    assert any("not production-grade" in c.value for c in at.caption)


# ---- Attendance ---------------------------------------------------------------------------------------

def test_attendance_today_and_history(filled):
    at = open_page("Attendance")
    today, history = at.dataframe[0].value, at.dataframe[1].value
    assert list(today["Name"]) == ["Asha"]
    assert sorted(history["Name"]) == ["Asha", "Ravi"]


def test_attendance_search(filled):
    at = open_page("Attendance")
    at.text_input[0].input("rav").run()
    assert any("No attendance today" in i.value for i in at.info)    # Ravi was 3 days ago
    assert list(at.dataframe[0].value["Name"]) == ["Ravi"]           # only the history table remains


# ---- Recognition Logs ---------------------------------------------------------------------------------

def test_logs_counts_and_filter(filled):
    at = open_page("Recognition Logs")
    assert (metric(at, "Known recognitions"), metric(at, "Unknown detections"), metric(at, "Liveness failed")) == \
        ("1", "1", "1")
    at.selectbox[0].set_value("Unknown").run()
    table = at.dataframe[0].value
    assert list(table["Name"]) == ["Unknown Person"] and list(table["Similarity"]) == [0.31]


# ---- table rows -------------------------------------------------------------------------------------------

def test_attendance_rows_use_local_time(filled):
    with filled.session() as s:
        records = repository.list_attendance(s)
    row = attendance_rows(records)[0]
    assert row["Name"] == "Asha" and row["Status"] == "Present"
    assert row["Time"] == records[0].timestamp.astimezone().strftime("%I:%M %p")


def test_log_rows_name_deleted_users(filled):
    with filled.session() as s:
        repository.delete_user(s, 2)
    names = {r["Result"]: r["Name"] for r in recognition_log_rows(filled)}
    assert names == {"Known": "Asha", "Unknown": "Unknown Person", "Liveness failed": "(deleted user)"}


def test_decision_rows():
    from types import SimpleNamespace

    d = SimpleNamespace(track_id=1, status="unknown", name=None, similarity=0.412, liveness="off",
                        access="Denied", attendance=None)
    assert decision_rows([d]) == [{"Face": 1, "Name": "Unknown Person", "Similarity": 0.41, "Status": "Unknown",
                                   "Liveness": "Off", "Access": "Denied", "Attendance": ""}]


def test_section_can_be_opened_by_url(db):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = "Attendance"
    at.run()
    assert not at.exception and at.title[0].value == "Attendance"


def test_unknown_page_in_url_opens_dashboard(db):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = "Nope"
    at.run()
    assert at.title[0].value == "Dashboard"


def test_dashboard_recent_recognitions_are_today_only(filled):
    with filled.session() as s:
        repository.add_recognition_log(s, user_id=None, timestamp=datetime.now(timezone.utc) - timedelta(days=2),
                                       similarity=0.11, result="unknown")
    at = open_page("Dashboard")
    recent = at.dataframe[1].value
    assert len(recent) == 3 and 0.11 not in list(recent["Similarity"])
