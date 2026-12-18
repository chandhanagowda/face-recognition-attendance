"""Register a new user from the webcam (Phase 6).

Run:  python -m demos.register_user --name "Asha Rao" --email asha@example.com --employee-id EMP001
Keys: q or Esc = cancel

The window shows live feedback ("Move closer", "Hold still", ...). Good samples are
taken automatically; after the last one the user is saved to the database.
Only embeddings are stored, never camera images.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2

from app.camera import open_camera, read_frame
from app.database.database import Database
from app.services.face_pipeline import FacePipeline
from app.services.registration_service import RegistrationError, RegistrationSession, validate_user_info
from demos import run_demo

WINDOW = "Registration (q: cancel)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Register a new user from the webcam")
    parser.add_argument("--name", required=True)
    parser.add_argument("--email", required=True)
    parser.add_argument("--employee-id", required=True)
    args = parser.parse_args()

    try:
        user = validate_user_info(args.name, args.email, args.employee_id)
    except RegistrationError as exc:
        print(f"Invalid details: {exc}")
        return 2

    db = Database()
    print("Loading models...")
    with FacePipeline() as pipeline, open_camera() as cap:
        session = RegistrationSession(pipeline, user)
        feedback = None
        while feedback is None or not feedback.done:
            frame = read_frame(cap)
            feedback = session.add_frame(frame, time.monotonic())

            out = frame.copy()
            color = (0, 200, 0) if feedback.accepted else (0, 165, 255)
            cv2.putText(out, feedback.message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            progress = f"{user.name}: {feedback.samples_collected}/{feedback.samples_needed} samples"
            cv2.putText(out, progress, (10, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            bar = int(out.shape[1] * feedback.samples_collected / feedback.samples_needed)
            cv2.rectangle(out, (0, out.shape[0] - 6), (bar, out.shape[0]), (0, 200, 0), -1)
            cv2.imshow(WINDOW, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                print("Cancelled: nothing was saved.")
                cv2.destroyAllWindows()
                return 1
        cv2.destroyAllWindows()

        try:
            saved = session.complete(db)
        except RegistrationError as exc:
            print(f"Registration failed: {exc}")
            return 1
    print(f"Registered {saved.name} ({saved.employee_id}) with {len(session.embeddings)} samples, id={saved.id}")
    return 0


if __name__ == "__main__":
    sys.exit(run_demo(main))
