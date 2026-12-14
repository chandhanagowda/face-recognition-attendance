"""Phase 1 sanity check: are all libraries installed and is the webcam reachable?

Run:
    python -m app.check_environment            # libraries only
    python -m app.check_environment --camera   # also grab one webcam frame
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's C++ start-up noise

# (import name, label shown to the user)
REQUIRED = [
    ("numpy", "NumPy"),
    ("cv2", "OpenCV"),
    ("mediapipe", "MediaPipe"),
    ("tensorflow", "TensorFlow"),
    ("keras", "Keras"),
    ("sklearn", "scikit-learn"),
    ("sqlalchemy", "SQLAlchemy"),
    ("streamlit", "Streamlit"),
    ("dotenv", "python-dotenv"),
]


def check_libraries() -> bool:
    ok = True
    print(f"Python      {platform.python_version()}  ({sys.executable})")
    for module_name, label in REQUIRED:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"[ok]   {label:<14}{version}")
        except Exception as exc:  # ImportError, or a DLL error on Windows
            ok = False
            print(f"[FAIL] {label:<14}{type(exc).__name__}: {exc}")
    return ok


def check_tensorflow() -> None:
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow devices: {'GPU x%d' % len(gpus) if gpus else 'CPU only (fine for this project)'}")
    # A tiny computation proves the runtime actually works, not just that it imports.
    result = tf.reduce_sum(tf.constant([[1.0, 2.0], [3.0, 4.0]])).numpy()
    print(f"TensorFlow test computation: 1+2+3+4 = {result:g}")


def check_mediapipe() -> None:
    import mediapipe as mp

    has_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
    has_tasks = hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")
    print(f"MediaPipe Face Mesh (solutions API): {'available' if has_solutions else 'not available'}")
    print(f"MediaPipe FaceLandmarker (tasks API): {'available' if has_tasks else 'not available'}")


def check_camera() -> bool:
    import cv2

    from app.config import settings

    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY  # DirectShow opens faster on Windows
    cap = cv2.VideoCapture(settings.camera_index, backend)
    try:
        if not cap.isOpened():
            print(f"[FAIL] Could not open camera {settings.camera_index}. Is it connected or used by another app?")
            return False
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[FAIL] Camera opened but returned no frame.")
            return False
        h, w = frame.shape[:2]
        print(f"[ok]   Camera {settings.camera_index}: captured a {w}x{h} frame")
        return True
    finally:
        cap.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", action="store_true", help="also try to read one frame from the webcam")
    args = parser.parse_args()

    ok = check_libraries()
    if ok:
        check_tensorflow()
        check_mediapipe()
    if args.camera:
        ok = check_camera() and ok
    print("\nEnvironment OK" if ok else "\nEnvironment has problems (see [FAIL] lines above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
