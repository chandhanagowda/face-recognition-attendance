"""Phase 12 tests: the Streamlit dashboard, run headless with Streamlit's AppTest.

Every test uses a temporary database. The camera is never opened: camera pages are
checked with the camera toggle off; the camera loop itself is covered by the
recognition/registration service tests.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import re
from html import escape, unescape
from pathlib import Path
from types import SimpleNamespace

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


def page_html(at: AppTest) -> str:
    """All HTML the page wrote with st.markdown (cards, tables, banners)."""
    return "\n".join(m.value for m in at.markdown)


def card(at: AppTest, label: str) -> str:
    """The big number on the card with this label."""
    match = re.search(rf"<span>{re.escape(escape(label))}</span>.*?<span class=\"fa-value\">(.*?)</span>",
                      page_html(at), re.S)
    assert match, f"no card {label!r}"
    return unescape(match.group(1))


def table(at: AppTest, name: str) -> list[dict]:
    """Rows of the HTML table marked data-table=name ([] when it shows its empty message)."""
    markup = page_html(at)
    match = re.search(rf'<table class="fa-table" data-table="{name}">(.*?)</table>', markup, re.S)
    if not match:
        assert f'data-table="{name}"' in markup, f"no table {name!r}"
        return []
    no_avatar = lambda cell: re.sub(r'<span class="fa-avatar".*?</span>', "", cell)  # noqa: E731
    text = lambda cell: unescape(re.sub(r"<[^>]+>", "", no_avatar(cell))).strip()  # noqa: E731
    head = [text(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", match.group(1), re.S)]
    rows = re.findall(r"<tr>(.*?)</tr>", match.group(1).split("</thead>")[1], re.S)
    return [dict(zip(head, (text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)))) for r in rows]


# ---- every section opens ------------------------------------------------------------------------------

@pytest.mark.parametrize("page", ["Dashboard", "Registration", "Recognition", "Attendance", "Recognition Logs"])
def test_every_section_opens_on_an_empty_database(db, page):
    at = open_page(page)
    assert at.title[0].value == page


def test_sidebar_lists_the_five_sections(db):
    at = open_page("Dashboard")
    labels = [label.split(": ", 1)[1] for label in at.sidebar.radio[0].options]   # ":material/icon: Name"
    assert labels == ["Dashboard", "Registration", "Recognition", "Attendance", "Recognition Logs"]


# ---- Dashboard ----------------------------------------------------------------------------------------

def test_dashboard_numbers(filled):
    at = open_page("Dashboard")
    assert card(at, "Registered users") == "2"
    assert card(at, "Today's attendance") == "1 / 2"
    assert card(at, "Recognized") == "1"
    assert card(at, "Unknown detections") == "1"
    html = page_html(at)
    assert "failed the liveness check" in html and "?page=Recognition+Logs" in html
    assert "50%" in html and "0.93 avg" in html and "Below 0.50" in html
    assert "Not yet marked" in html and "Ravi" in html               # not yet marked today
    assert [r["Name"] for r in table(at, "today")] == ["Asha"]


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
    assert [r["Name"] for r in table(at, "users")] == ["Asha", "Ravi"]
    assert "2 enrolled" in page_html(at)


# ---- Recognition --------------------------------------------------------------------------------------

def test_recognition_waits_for_camera_toggle(db):
    at = open_page("Recognition")
    assert at.toggle[0].label == "Run camera" and at.toggle[0].value is False
    html = page_html(at)
    assert "Turn on the camera" in html and "Webcam feed is paused" in html and "Camera standby" in html
    assert any("not production-grade" in c.value for c in at.caption)


def test_turn_on_camera_button_switches_the_toggle(db, monkeypatch):
    import app.dashboard.pages as pages
    from app.camera import CameraError

    def no_camera(*_):
        raise CameraError("Could not open camera 0.")
    monkeypatch.setattr(pages, "get_pipeline", lambda: SimpleNamespace(model_name="fake"))
    monkeypatch.setattr(pages, "open_camera", no_camera)
    at = open_page("Recognition")
    next(b for b in at.button if b.label == "Turn on camera").click().run()
    assert at.toggle[0].value is True
    assert "Could not open camera" in at.error[0].value


# ---- Attendance ---------------------------------------------------------------------------------------

def test_attendance_today_and_history(filled):
    at = open_page("Attendance")
    assert [r["Name"] for r in table(at, "today")] == ["Asha"]
    assert sorted(r["Name"] for r in table(at, "history")) == ["Asha", "Ravi"]
    assert table(at, "today")[0]["Status"] == "Present" and table(at, "today")[0]["Similarity"] == "0.93"


def test_attendance_search(filled):
    at = open_page("Attendance")
    at.text_input[0].input("rav").run()
    assert table(at, "today") == [] and "No attendance today" in page_html(at)    # Ravi was 3 days ago
    assert [r["Name"] for r in table(at, "history")] == ["Ravi"]


# ---- Recognition Logs ---------------------------------------------------------------------------------

def test_logs_counts_and_filter(filled):
    at = open_page("Recognition Logs")
    assert (card(at, "Known recognitions"), card(at, "Unknown detections"), card(at, "Liveness failed")) == \
        ("1", "1", "1")
    at.selectbox[0].set_value("Unknown").run()
    rows = table(at, "logs")
    assert [(r["Name"], r["Similarity"], r["Result"]) for r in rows] == [("Unknown Person", "0.31", "Unknown")]
    assert (card(at, "Known recognitions"), card(at, "Unknown detections")) == ("0", "1")


def test_logs_counts_are_not_capped_by_the_table(filled, monkeypatch):
    import app.dashboard.pages as pages

    monkeypatch.setattr(pages, "LOG_TABLE_LIMIT", 2)      # 3 logs, the table draws 2
    at = open_page("Recognition Logs")
    assert len(table(at, "logs")) == 2
    assert (card(at, "Known recognitions"), card(at, "Unknown detections"), card(at, "Liveness failed")) == \
        ("1", "1", "1")
    assert any("newest 2 of 3" in c.value for c in at.caption)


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


def test_address_follows_the_sidebar(db):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = "Attendance"             # e.g. arrived through a link
    at.run()
    at.sidebar.radio[0].set_value("Recognition Logs").run()
    assert at.title[0].value == "Recognition Logs"
    assert at.query_params["page"] == "Recognition Logs"     # a refresh reopens this page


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
    recent = table(at, "recent")
    assert len(recent) == 3 and "0.11" not in [r["Similarity"] for r in recent]


def test_names_cannot_inject_html(db):
    """Text from the database is escaped: a 'name' containing HTML is shown as text."""
    with db.session() as s:
        repository.create_user(s, name='<img src=x onerror="alert(1)">', email="x@example.com", employee_id="EMP9",
                               embedding=np.array([1, 0, 0], np.float32), model_name="fake", samples=[])
    at = open_page("Registration")
    html = page_html(at)
    assert "<img src=x" not in html and "&lt;img src=x" in html
    assert table(at, "users")[0]["Name"] == '<img src=x onerror="alert(1)">'


def test_avatars_show_initials_without_any_image():
    from app.dashboard.ui import avatar

    initials = lambda name: re.sub(r"<[^>]+>", "", avatar(name))  # noqa: E731
    assert initials("Daniel Brooks") == "DB"
    assert initials("Maria de la Cruz") == "MC"          # first and last name
    assert initials("Asha") == "A"
    assert initials("élise martin") == "ÉM"
    assert initials("Unknown Person") == "?"
    assert initials("<b>x y") == "&lt;Y"                  # escaped like every other value
    assert avatar("Kenji Sato") == avatar("Kenji Sato")   # same colour on every page
    assert "<img" not in avatar("Kenji Sato")


def test_tables_show_avatars_next_to_names(filled):
    at = open_page("Attendance")
    assert re.search(r'<span class="fa-avatar"[^>]*>A</span>Asha', page_html(at))
    assert table(at, "today")[0]["Name"] == "Asha"
