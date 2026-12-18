"""Phase 13 tests: failures give clear messages instead of crashes or silent misbehaviour.

Covers settings validation, the shared AppError type, camera failures, the demos'
error wrapper (including real `python -m demos...` runs), and the dashboard showing
errors in the page.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from sqlalchemy.exc import OperationalError
from streamlit.testing.v1 import AppTest

import app.database.database as database_module
from app.camera import CameraError, open_camera, read_frame
from app.config import Settings, settings
from app.database.database import SchemaError
from app.errors import AppError, ConfigError, configure_logging
from app.model_files import ModelDownloadError
from app.services.registration_service import RegistrationError

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "streamlit_app.py")


# ---- settings ---------------------------------------------------------------------------------------

def test_default_settings_are_valid():
    Settings()


@pytest.mark.parametrize("change, message", [
    ({"recognition_threshold": 5.0}, "RECOGNITION_THRESHOLD=5.0: must be between -1 and 1"),
    ({"liveness_mode": "smile"}, "LIVENESS_MODE='smile': must be one of blink, movement, either"),
    ({"face_detector": "insightface"}, "FACE_DETECTOR"),
    ({"decision_frames": 0}, "DECISION_FRAMES=0: must be at least 1"),
    ({"attendance_cooldown_minutes": -5.0}, "ATTENDANCE_COOLDOWN_MINUTES"),
    ({"liveness_ear_drop": 0.9, "liveness_ear_reopen": 0.8}, "must be below LIVENESS_EAR_REOPEN"),
    ({"registration_yaw_min": 0.8}, "must be below REGISTRATION_YAW_MAX"),
    ({"log_level": "LOUD"}, "LOG_LEVEL"),
])
def test_invalid_setting_is_rejected(change, message):
    with pytest.raises(ConfigError, match="Invalid settings") as info:
        replace(settings, **change)
    assert message in str(info.value)


def test_all_problems_reported_together():
    with pytest.raises(ConfigError) as info:
        replace(settings, recognition_threshold=2.0, decision_frames=0, liveness_mode="x")
    assert str(info.value).count("\n") == 3


def test_bad_env_value_stops_with_clear_message():
    result = run_module("demos.attendance", RECOGNITION_THRESHOLD="5", LIVENESS_MODE="smile")
    assert result.returncode == 2
    assert "Error: Invalid settings" in result.stderr and "LIVENESS_MODE='smile'" in result.stderr
    assert "Traceback" not in result.stderr


# ---- one error family -------------------------------------------------------------------------------

def test_expected_errors_share_one_base_class():
    from app.recognition.embedding_model import WeightLoadError

    for error in (ConfigError, CameraError, ModelDownloadError, WeightLoadError, SchemaError, RegistrationError):
        assert issubclass(error, AppError), error
    assert issubclass(CameraError, RuntimeError) and issubclass(RegistrationError, ValueError)  # old bases kept


def test_logging_level_comes_from_settings():
    root = logging.getLogger()
    before = root.level
    try:
        configure_logging("WARNING")
        assert root.level == logging.WARNING
    finally:
        root.setLevel(before)


# ---- camera -----------------------------------------------------------------------------------------

def test_missing_camera_gives_clear_error():
    with pytest.raises(CameraError, match="Could not open camera 47"):
        with open_camera(47):
            pass


def test_camera_that_stops_sending_frames():
    class DeadCamera:
        def read(self):
            return False, None

    with pytest.raises(CameraError, match="stopped returning frames"):
        read_frame(DeadCamera())


def test_frames_are_mirrored():
    frame = np.arange(12, dtype=np.uint8).reshape(1, 4, 3)

    class OneFrame:
        def read(self):
            return True, frame

    assert np.array_equal(read_frame(OneFrame()), frame[:, ::-1])
    assert np.array_equal(read_frame(OneFrame(), mirror=False), frame)


# ---- demos ------------------------------------------------------------------------------------------

def run_module(module: str, *args: str, **env: str) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", **env}
    return subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=environment,
                           capture_output=True, text=True, timeout=120)


def test_run_demo_exit_codes(capsys):
    from demos import run_demo

    def fails(error):
        def main():
            raise error
        return main

    assert run_demo(lambda: None) == 0
    assert run_demo(lambda: 3) == 3
    assert run_demo(fails(CameraError("Could not open camera 0"))) == 1
    assert "Error: Could not open camera 0" in capsys.readouterr().err
    assert run_demo(fails(OperationalError("SELECT", {}, Exception("database is locked")))) == 1
    assert "Database error: OperationalError" in capsys.readouterr().err
    assert run_demo(fails(KeyboardInterrupt())) == 130
    with pytest.raises(ZeroDivisionError):        # real bugs are NOT hidden
        run_demo(fails(ZeroDivisionError()))


def old_database(tmp_path) -> Path:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE recognition_logs (id INTEGER PRIMARY KEY, user_id INTEGER, timestamp DATETIME,"
                     " similarity_score FLOAT, result VARCHAR(20), created_at DATETIME)")
    return path


def test_demo_with_old_database_file(tmp_path):
    url = f"sqlite:///{old_database(tmp_path).as_posix()}"
    result = run_module("demos.attendance", DATABASE_URL=url)
    assert result.returncode == 1
    assert "Error: The database" in result.stderr and "missing reason" in result.stderr
    assert "Traceback" not in result.stderr


def test_demo_works_on_a_fresh_database(tmp_path):
    result = run_module("demos.attendance", DATABASE_URL=f"sqlite:///{(tmp_path / 'new.db').as_posix()}")
    assert result.returncode == 0 and "0 record(s)" in result.stdout


# ---- dashboard --------------------------------------------------------------------------------------

@pytest.fixture
def dashboard_db(tmp_path, monkeypatch):
    def use(path: Path):
        monkeypatch.setattr(database_module, "settings", replace(settings, database_url=f"sqlite:///{path.as_posix()}"))
        st.cache_resource.clear()
    use(tmp_path / "dashboard.db")
    yield use
    st.cache_resource.clear()


def open_page(name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    if name != "Dashboard":
        at.sidebar.radio[0].set_value(name).run()
    return at


def test_dashboard_shows_old_database_error(tmp_path, dashboard_db):
    dashboard_db(old_database(tmp_path))
    at = open_page("Dashboard")
    assert not at.exception
    assert "older version" in at.error[0].value


def test_dashboard_shows_database_error(dashboard_db, monkeypatch):
    import app.dashboard.pages as pages

    def locked(*_):
        raise OperationalError("SELECT", {}, Exception("database is locked"))
    monkeypatch.setattr(pages, "dashboard_stats", locked)
    at = open_page("Dashboard")
    assert not at.exception and "Database error (OperationalError)" in at.error[0].value


def test_recognition_shows_model_download_error(dashboard_db, monkeypatch):
    import app.dashboard.pages as pages

    def offline():
        raise ModelDownloadError("Could not download face_landmarker.task: no internet")
    monkeypatch.setattr(pages, "get_pipeline", offline)
    at = open_page("Recognition")
    at.toggle[0].set_value(True).run()
    assert not at.exception and "no internet" in at.error[0].value


def test_registration_camera_failure_is_reported_and_cleared(dashboard_db, monkeypatch):
    import app.dashboard.pages as pages

    def no_camera(*_):
        raise CameraError("Could not open camera 0. Is it connected, or in use by another app?")
    monkeypatch.setattr(pages, "get_pipeline", lambda: object())
    monkeypatch.setattr(pages, "open_camera", no_camera)
    at = open_page("Registration")
    at.text_input[0].input("Asha Rao")
    at.text_input[1].input("asha@example.com")
    at.text_input[2].input("EMP001")
    at.button[0].click().run()
    assert not at.exception
    assert any("Could not open camera" in e.value for e in at.error)
    assert "registering" not in at.session_state                   # the next attempt starts clean
