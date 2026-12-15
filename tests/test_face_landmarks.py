"""Phase 3 tests: facial landmarks on the public-domain test photo."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.detection.face_detector import FaceDetection
from app.landmarks.face_landmarks import (
    KEY_POINTS,
    NUM_LANDMARKS,
    REGIONS,
    FaceLandmarks,
    create_landmark_detector,
    draw_landmarks,
)
from tests.conftest import ASTRONAUT_FACE_BOX


@pytest.fixture(scope="module")
def landmarker():
    from app.model_files import ModelDownloadError

    try:
        detector = create_landmark_detector()
    except ModelDownloadError as exc:
        pytest.skip(f"FaceLandmarker model not available offline: {exc}")
    yield detector
    detector.close()


@pytest.fixture(scope="module")
def face(landmarker, face_image) -> FaceLandmarks:
    faces = landmarker.detect(face_image)
    assert len(faces) == 1
    return faces[0]


# ---- the basics -----------------------------------------------------------

def test_478_landmarks_in_pixel_coordinates(face):
    assert face.points.shape == (NUM_LANDMARKS, 3)
    x, y, w, h = ASTRONAUT_FACE_BOX
    # Landmarks lie on the face found by Phase 2 (small tolerance for the jaw outline).
    assert (face.points[:, 0] > x - 15).all() and (face.points[:, 0] < x + w + 15).all()
    assert (face.points[:, 1] > y - 15).all() and (face.points[:, 1] < y + h + 15).all()


def test_regions_cover_expected_parts():
    assert set(REGIONS) == {
        "face_oval", "left_eyebrow", "right_eyebrow", "left_eye", "right_eye",
        "left_iris", "right_iris", "nose", "lips",
    }
    assert len(REGIONS["left_iris"]) == 4 and len(REGIONS["right_iris"]) == 4
    assert all(0 <= i < NUM_LANDMARKS for ids in REGIONS.values() for i in ids)


# ---- anatomy: points are where a face's parts really are -------------------

def test_vertical_order_of_face_parts(face):
    """Forehead above eyebrows above eyes above nose tip above lips above chin."""
    y = lambda name: face.region(name)[:, 1].mean()
    assert face.point("forehead")[1] < y("left_eyebrow") < y("left_eye")
    assert y("right_eyebrow") < y("right_eye")
    assert y("left_eye") < face.point("nose_tip")[1] < y("lips") < face.point("chin")[1]


def test_left_and_right_are_from_the_persons_point_of_view(face):
    # The person's right eye appears on the LEFT of the image (smaller x).
    assert face.region("right_eye")[:, 0].mean() < face.region("left_eye")[:, 0].mean()
    assert face.point("right_eye_outer")[0] < face.point("right_eye_inner")[0]
    assert face.point("left_eye_inner")[0] < face.point("left_eye_outer")[0]


def test_iris_centres_lie_inside_their_eyes(face):
    right, left = face.eye_centers()
    for center, eye in ((right, "right_eye"), (left, "left_eye")):
        pts = face.region(eye)
        assert pts[:, 0].min() < center[0] < pts[:, 0].max()
        assert pts[:, 1].min() - 2 < center[1] < pts[:, 1].max() + 2


def test_key_points_are_where_their_names_say(face):
    box_x, box_y, box_w, box_h = face.bounding_box()
    assert face.point("chin")[1] == pytest.approx(box_y + box_h, abs=3)  # lowest point
    assert face.point("forehead")[1] == pytest.approx(box_y, abs=3)      # highest point
    nose_x = face.point("nose_tip")[0]
    right, left = face.eye_centers()
    assert right[0] < nose_x < left[0]                                    # nose between the eyes


# ---- crop-based detection (pairs each Phase 2 box with its landmarks) ------

def test_detect_for_face_matches_full_image(landmarker, face_image, face, yunet_detector):
    detection = yunet_detector.detect(face_image)[0]
    from_crop = landmarker.detect_for_face(face_image, detection)
    assert from_crop is not None
    # Same face, so the same points (to within a few pixels), now in full-frame coordinates.
    error = np.linalg.norm(from_crop.points[:, :2] - face.points[:, :2], axis=1)
    assert np.median(error) < 3.0


def test_detect_for_face_keeps_faces_apart(landmarker, yunet_detector, face_image):
    group = np.hstack([face_image, face_image])  # same face twice: left copy and right copy
    detections = yunet_detector.detect(group)
    assert len(detections) == 2
    for det in detections:
        lm = landmarker.detect_for_face(group, det)
        x, _, w, _ = det.box
        assert x - 15 < lm.point("nose_tip")[0] < x + w + 15  # landmarks belong to THIS box


def test_detect_finds_several_faces(landmarker, face_image):
    # Full-frame mode needs each face to be reasonably large in the image (see
    # detect_for_face), so use four tightly cropped copies of the face in a 2x2 grid.
    crop = face_image[20:240, 113:333]
    grid = np.vstack([np.hstack([crop, crop])] * 2)
    assert len(landmarker.detect(grid)) == 4


def test_no_face(landmarker):
    blank = np.zeros((480, 640, 3), np.uint8)
    assert landmarker.detect(blank) == []
    assert landmarker.detect_for_face(blank, FaceDetection(box=(100, 100, 120, 120), score=0.9)) is None


def test_empty_box_returns_none(landmarker, face_image):
    assert landmarker.detect_for_face(face_image, FaceDetection(box=(5, 5, 0, 0), score=0.9)) is None


@pytest.mark.parametrize("bad", [np.zeros((50, 50), np.uint8), np.zeros((0, 0, 3), np.uint8), None])
def test_invalid_input_rejected(landmarker, bad):
    with pytest.raises(ValueError):
        landmarker.detect(bad)


def test_rotation_moves_landmarks_with_the_face(landmarker, face_image, face):
    """Tilting the photo tilts the eye line by the same angle (what Phase 4 relies on)."""
    h, w = face_image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 1.0)  # 15 deg counter-clockwise
    rotated = landmarker.detect(cv2.warpAffine(face_image, matrix, (w, h)))[0]

    def eye_angle(f):
        (rx, ry), (lx, ly) = f.eye_centers()
        return np.degrees(np.arctan2(ly - ry, lx - rx))

    assert eye_angle(face) - eye_angle(rotated) == pytest.approx(15, abs=3)


# ---- data class and drawing ------------------------------------------------

def test_face_landmarks_validates_shape():
    with pytest.raises(ValueError):
        FaceLandmarks(np.zeros((68, 3), np.float32))


def test_unknown_names_raise_key_error(face):
    with pytest.raises(KeyError):
        face.point("third_eye")
    with pytest.raises(KeyError):
        face.region("ears")


def test_key_point_indices_are_valid():
    assert all(0 <= i < NUM_LANDMARKS for i in KEY_POINTS.values())


@pytest.mark.parametrize("show_mesh", [False, True])
def test_draw_landmarks_returns_new_image(face_image, face, show_mesh):
    original = face_image.copy()
    out = draw_landmarks(face_image, [face], show_mesh=show_mesh)
    assert np.array_equal(face_image, original)
    assert not np.array_equal(out, original)
    assert np.array_equal(draw_landmarks(face_image, []), original)


def test_context_manager_closes():
    with create_landmark_detector() as detector:
        assert detector is not None
