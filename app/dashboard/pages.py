"""The five dashboard sections: Dashboard, Registration, Recognition, Attendance, Recognition Logs.

Pages only display things and call services; all logic lives in app/services.

The webcam runs on the computer where Streamlit runs (this is a local app): while the
"Run camera" toggle is on, the page reads frames in a loop and updates one image.
Turning the toggle off (or switching page) makes Streamlit stop the script; the camera
is released by open_camera's `finally`.
"""
from __future__ import annotations

import time
from datetime import date, timedelta

import cv2
import numpy as np
import streamlit as st

from app.camera import CameraError, open_camera, read_frame
from app.errors import AppError
from app.config import settings
from app.dashboard import ui
from app.dashboard.resources import get_database, get_pipeline
from app.database import repository
from app.services.attendance_service import AttendanceService
from app.services.report_service import (
    RESULT_LABELS,
    attendance_rows,
    dashboard_stats,
    decision_rows,
    recognition_counts,
    recognition_log_rows,
)

DARK_FRAME = 25          # mean brightness (0-255) below which the camera is probably covered
REGISTRATION_TIMEOUT_S = 60
LOG_TABLE_LIMIT = 1000   # rows drawn in the Recognition Logs table


def _date_range(label: str, days_back: int, key: str) -> tuple[date, date]:
    """A from-to date picker. While only the first date is picked, use it for both ends."""
    end = date.today()
    picked = st.date_input(label, (end - timedelta(days=days_back), end), max_value=end, key=key)
    if not isinstance(picked, tuple):
        return picked, picked
    return (picked[0], picked[1]) if len(picked) == 2 else (picked[0], picked[0])


def _dark_warning(frame: np.ndarray, slot) -> None:
    if float(frame.mean()) < DARK_FRAME:
        slot.warning("The camera image is almost black. Is the lens covered or the room dark?")
    else:
        slot.empty()


def _header(title: str, subtitle: str, pill: str = "", pill_colour: str = "green") -> None:
    left, right = st.columns([4, 1])
    with left:
        st.title(title)
        st.caption(subtitle)
    if pill:
        ui.html(f'<div class="fa-right"><span class="fa-pill fa-{pill_colour}">{ui.esc(pill)}</span></div>', right)


# ---- Dashboard ------------------------------------------------------------------------------------

def dashboard_page() -> None:
    db = get_database()
    stats = dashboard_stats(db)
    live = settings.liveness_enabled
    _header("Dashboard", f"Today, {stats.day:%A %d %B %Y}",
            "Liveness check active" if live else "Liveness check off", "green" if live else "grey")

    recent = recognition_log_rows(db, start=stats.day, end=stats.day, limit=10)   # today only
    known = [r["Similarity"] for r in recognition_log_rows(db, "known", stats.day, stats.day, limit=None)]
    ui.cards([
        {"label": "Registered users", "value": stats.total_users, "icon": "group", "sub": "Active roster"},
        {"label": "Today's attendance", "value": f"{stats.present} / {stats.total_users}", "icon": "how_to_reg",
         "sub": f"{stats.attendance_rate:.0%}", "bar": stats.attendance_rate},
        {"label": "Recognized", "value": stats.known, "icon": "verified_user",
         "sub": f"{sum(known) / len(known):.2f} avg" if known else "no matches yet"},
        {"label": "Unknown detections", "value": stats.unknown, "icon": "person_search",
         "sub": f"Below {settings.recognition_threshold:.2f}"},
    ])
    if stats.liveness_failed:
        ui.banner("warn", f"{stats.liveness_failed} recognition(s) today failed the liveness check "
                  "(possible photo attempts).", "See Recognition Logs", "Recognition Logs")

    left, right = st.columns(2)
    with left:
        rows = attendance_rows(AttendanceService(db).for_day())
        ui.panel_head("Today's attendance", f"{len(rows)} present")
        ui.table([{k: r[k] for k in ("Name", "Time", "Similarity", "Status")} for r in rows],
                 "Nobody marked yet today.", "today",
                 foot=("Not yet marked", ", ".join(stats.absent)) if stats.absent else None)
    with right:
        ui.panel_head("Recent recognitions", f"{len(recent)} events")
        ui.table([{"Time": r["Time"][:5] + r["Time"][8:],          # 11:12:01 AM -> 11:12 AM (fits the panel)
                   **{k: r[k] for k in ("Result", "Name", "Similarity")}} for r in recent],
                 "No recognitions logged today.", "recent")


# ---- Registration -----------------------------------------------------------------------------------

def registration_page() -> None:
    from app.services.registration_service import RegistrationError, RegistrationSession, validate_user_info

    _header("Registration", f"Enter the details, then look at the camera. {settings.registration_samples} good "
            "samples are taken automatically. Only face embeddings are stored, never images.")

    form_col, guide_col = st.columns([3, 2])
    with form_col:
        with st.form("registration"):
            name = st.text_input("Name", placeholder="e.g. Priya Sharma")
            email = st.text_input("Email", placeholder="priya.sharma@company.com")
            employee_id = st.text_input("Employee ID", placeholder="EMP106")
            submitted = st.form_submit_button("Start webcam registration", type="primary", icon=":material/videocam:")
    with guide_col:
        guides = [f"{settings.registration_samples} face samples captured automatically",
                  "Face directly toward the camera in even light",
                  "Embeddings stored; camera frames are discarded"]
        items = "".join(f"<li>{ui.icon('check_circle')}<span>{ui.esc(g)}</span></li>" for g in guides)
        ui.html(f'<div class="fa-card fa-guides"><h4>{ui.icon("verified_user")} Enrollment guidelines</h4>'
                f'<ul>{items}</ul><div class="fa-target"><span>Sample target</span>'
                f'<b class="mono">0 / {settings.registration_samples}</b></div></div>')

    if submitted:
        try:
            st.session_state["registering"] = validate_user_info(name, email, employee_id)
        except RegistrationError as exc:
            st.error(str(exc))

    user = st.session_state.get("registering")
    if user is not None:
        if st.button("Cancel registration"):
            st.session_state.pop("registering", None)
            st.rerun()
        _capture_registration(user, RegistrationSession)

    _users_table()


def _capture_registration(user, RegistrationSession) -> None:
    status, frame_slot, warn_slot = st.empty(), st.empty(), st.empty()
    progress = st.progress(0.0, text=f"Registering {user.name}")
    try:
        pipeline = get_pipeline()
        session = RegistrationSession(pipeline, user)
        started = time.monotonic()
        with open_camera() as cap:
            feedback = None
            while feedback is None or not feedback.done:
                if time.monotonic() - started > REGISTRATION_TIMEOUT_S:
                    status.error("No good samples within 60 seconds. Check the lighting and try again.")
                    st.session_state.pop("registering", None)
                    return
                frame = read_frame(cap)
                feedback = session.add_frame(frame, time.monotonic())
                _dark_warning(frame, warn_slot)
                (status.success if feedback.accepted else status.info)(feedback.message)
                progress.progress(feedback.samples_collected / feedback.samples_needed,
                                  text=f"{feedback.samples_collected}/{feedback.samples_needed} samples")
                frame_slot.image(frame, channels="BGR")
        saved = session.complete(get_database())
        st.session_state.pop("registering", None)
        status.success(f"Registered {saved.name} ({saved.employee_id}).")
        frame_slot.empty()
    except AppError as exc:            # camera, models or registration: clear the attempt, show why
        st.session_state.pop("registering", None)
        status.error(str(exc))


def _users_table() -> None:
    db = get_database()
    with db.session() as s:
        users = [(u.id, u.name, u.email, u.employee_id, u.created_at) for u in repository.list_users(s)]
    ui.panel_head("Registered users", f"{len(users)} enrolled")
    ui.table([{"Name": n, "Email": e, "Employee ID": emp, "Registered": c.astimezone().strftime("%Y-%m-%d")}
              for _, n, e, emp, c in users], "No users registered yet.", "users")
    if not users:
        return
    with st.expander("Delete a user"):
        st.caption("Deletes their face embeddings. Attendance history keeps the name.")
        choice = st.selectbox("User", users, format_func=lambda u: f"{u[1]} ({u[3]})", key="delete_user")
        if st.button("Delete", type="secondary"):
            with db.session() as s:
                repository.delete_user(s, choice[0])
            st.success(f"Deleted {choice[1]}.")
            st.rerun()


# ---- Recognition ------------------------------------------------------------------------------------

def _turn_on_camera() -> None:
    st.session_state["run_recognition"] = True


def recognition_page() -> None:
    _header("Recognition", "Liveness is a basic check, not production-grade anti-spoofing.")
    liveness = "on (blink or turn your head)" if settings.liveness_enabled else "off"
    ui.html('<div class="fa-chips">'
            f'<span class="fa-chip">Threshold <code>{settings.recognition_threshold:.2f}</code></span>'
            f'<span class="fa-chip">Liveness {ui.esc(liveness)}</span>'
            f'<span class="fa-chip">Cooldown <code>{settings.attendance_cooldown_minutes:g} min</code></span></div>')

    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 1.4, 1])
        run = c1.toggle("Run camera", key="run_recognition")
        show_landmarks = c2.toggle("Show facial landmarks", value=True)
        ui.html(f'<div class="fa-right" style="padding-top:0"><span class="fa-pill fa-{"green" if run else "grey"}">'
                f'{"Camera live" if run else "Camera standby"}</span></div>', c3)

    if not run:
        with st.container(border=True):
            ui.banner("info", "Turn on the camera to start recognising faces.")
            ui.html(f'<div class="fa-placeholder"><span class="fa-round">{ui.icon("videocam_off")}</span>'
                    "<b>Webcam feed is paused</b>Enable Run camera above to begin live face detection and "
                    "liveness verification.</div>")
            _, mid, _ = st.columns([2, 1, 2])
            mid.button("Turn on camera", type="primary", icon=":material/videocam:", on_click=_turn_on_camera,
                       width="stretch")
        return

    from app.landmarks.face_landmarks import draw_landmarks
    from app.recognition.face_matcher import FaceMatcher
    from app.services.recognition_service import RecognitionService
    from app.visualization import draw_decisions

    db = get_database()
    try:
        pipeline = get_pipeline()
        matcher = FaceMatcher.from_database(db, pipeline.model_name)
        if len(matcher) == 0:
            st.warning("No users are registered, so every face will be Unknown. Register someone first.")
        service = RecognitionService(pipeline, matcher, db)
        frame_slot, warn_slot, table_slot = st.empty(), st.empty(), st.empty()
        shown_rows = None
        with open_camera() as cap:
            while True:
                frame = read_frame(cap)
                decisions = service.process(frame, time.monotonic())
                out = frame
                if show_landmarks:
                    out = draw_landmarks(out, [d.face.landmarks for d in decisions if d.face.landmarks is not None])
                out = draw_decisions(out, decisions)
                frame_slot.image(out, channels="BGR")
                _dark_warning(frame, warn_slot)
                rows = decision_rows(decisions)
                if rows != shown_rows:                 # redraw the table only when it changes
                    ui.table(rows, "No face in view.", "live", slot=table_slot)
                    shown_rows = rows
    except CameraError as exc:
        st.error(str(exc))


# ---- Attendance -------------------------------------------------------------------------------------

def attendance_page() -> None:
    _header("Attendance", "Daily check-in records and historical attendance logs.")
    service = AttendanceService(get_database())
    search = st.text_input("Search by name", placeholder="e.g. Asha")
    today, history = st.tabs(["Today", "History"])

    with today:
        rows = attendance_rows(service.for_day(search=search or None))
        st.caption(f"{len(rows)} record(s) today")
        ui.table(rows, "No attendance today.", "today")

    with history:
        start, stop = _date_range("Dates", 30, key="attendance_dates")
        rows = attendance_rows(service.history(start, stop, search=search or None))
        st.caption(f"{len(rows)} record(s) from {start:%d %b %Y} to {stop:%d %b %Y}")
        ui.table(rows, "No records.", "history")


# ---- Recognition Logs -------------------------------------------------------------------------------

def logs_page() -> None:
    _header("Recognition Logs", "Every decision at the camera. For unknown people only the time and score are "
            "kept: no image, no embedding.")
    options = {"All": None, **{label: key for key, label in RESULT_LABELS.items()}}
    c1, c2 = st.columns(2)
    choice = c1.selectbox("Result", list(options))
    with c2:
        start, stop = _date_range("Dates", 7, key="log_dates")

    db, wanted = get_database(), options[choice]
    rows = recognition_log_rows(db, wanted, start, stop, limit=LOG_TABLE_LIMIT)
    # counted in the database: the table is capped, the totals must not be
    counts = {k: (n if wanted in (None, k) else 0) for k, n in recognition_counts(db, start, stop).items()}
    ui.cards([
        {"label": "Known recognitions", "value": counts["known"], "icon": "verified_user", "sub": "Passed liveness"},
        {"label": "Unknown detections", "value": counts["unknown"], "icon": "person_search", "sub": "Below threshold"},
        {"label": "Liveness failed", "value": counts["liveness_failed"], "icon": "gpp_maybe", "sub": "Possible spoof"},
    ])
    total = sum(counts.values())
    if total > len(rows):
        st.caption(f"Showing the newest {len(rows):,} of {total:,} entries. Narrow the dates to see older ones.")
    ui.table(rows, "No logs for these filters.", "logs")


# Sidebar icons (Material Symbols names)
ICONS = {
    "Dashboard": "space_dashboard",
    "Registration": "person_add",
    "Recognition": "center_focus_strong",
    "Attendance": "fact_check",
    "Recognition Logs": "history",
}

PAGES = {
    "Dashboard": dashboard_page,
    "Registration": registration_page,
    "Recognition": recognition_page,
    "Attendance": attendance_page,
    "Recognition Logs": logs_page,
}
