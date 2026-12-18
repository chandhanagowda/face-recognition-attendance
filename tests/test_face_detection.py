"""Phase 2 tests: face detection, cropping and drawing."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.detection import face_detector as fd
from app.detection.face_detector import (
    FaceDetection,
    HaarFaceDetector,
    YuNetFaceDetector,
    crop_face,
    draw_detections,
)
from tests.conftest import ASTRONAUT_FACE_BOX, iou


@pytest.fixture(params=["yunet", "haar"])
def detector(request, yunet_detector, haar_detector):
    return yunet_detector if request.param == "yunet" else haar_detector


# ---- one face -------------------------------------------------------------

def test_detects_single_face_in_right_place(detector, face_image):
    detections = detector.detect(face_image)
    assert len(detections) == 1
    assert iou(detections[0].box, ASTRONAUT_FACE_BOX) > 0.5


def test_yunet_score_and_keypoints(yunet_detector, face_image):
    det = yunet_detector.detect(face_image)[0]
    assert 0.8 <= det.score <= 1.0
    assert set(det.keypoints) == set(fd.KEYPOINT_NAMES)

    x, y, w, h = det.box
    for px, py in det.keypoints.values():
        assert x <= px <= x + w and y <= py <= y + h  # every keypoint is inside the face box
    kp = det.keypoints
    # The person's right eye is on the image's left; eyes are above the nose, nose above the mouth.
    assert kp["right_eye"][0] < kp["left_eye"][0]
    assert max(kp["right_eye"][1], kp["left_eye"][1]) < kp["nose_tip"][1] < kp["mouth_left"][1]


def test_haar_has_no_keypoints(haar_detector, face_image):
    det = haar_detector.detect(face_image)[0]
    assert det.keypoints is None and det.score == 1.0


# ---- no face --------------------------------------------------------------

@pytest.mark.parametrize(
    "image",
    [
        np.zeros((480, 640, 3), np.uint8),                                   # black frame (camera covered)
        np.full((480, 640, 3), 255, np.uint8),                               # white frame (overexposed)
        np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8),  # noise
    ],
    ids=["black", "white", "noise"],
)
def test_no_face_returns_empty_list(detector, image):
    assert detector.detect(image) == []


# ---- several faces --------------------------------------------------------

def test_detects_multiple_faces_largest_first(yunet_detector, face_image):
    small = cv2.resize(face_image, (384, 384))
    small = cv2.copyMakeBorder(small, 0, 128, 0, 0, cv2.BORDER_CONSTANT)  # pad to the same height
    group = np.hstack([small, face_image])  # small face on the left, large on the right

    detections = yunet_detector.detect(group)
    assert len(detections) == 2
    assert detections[0].area > detections[1].area
    assert detections[0].box[0] > 384  # the larger face is the right-hand one


def test_frame_size_can_change_between_calls(yunet_detector, face_image):
    assert len(yunet_detector.detect(face_image)) == 1
    assert len(yunet_detector.detect(cv2.resize(face_image, (300, 300)))) == 1
    assert len(yunet_detector.detect(face_image)) == 1


def test_faces_smaller_than_minimum_are_ignored(face_image):
    from app.model_files import ensure_model_file

    strict = YuNetFaceDetector(ensure_model_file("yunet"), min_face_size=150)
    assert strict.detect(face_image) == []  # the face is ~90 px wide


# ---- bad input ------------------------------------------------------------

@pytest.mark.parametrize(
    "bad",
    [np.zeros((100, 100), np.uint8), np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10, 4), np.uint8), "image.jpg"],
    ids=["grayscale", "empty", "4-channel", "string"],
)
def test_invalid_frames_rejected(detector, bad):
    with pytest.raises(ValueError):
        detector.detect(bad)


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        YuNetFaceDetector("unused.onnx", score_threshold=1.5)


# ---- helpers --------------------------------------------------------------

def test_clip_box_keeps_box_inside_frame():
    assert fd._clip_box(-10, -5, 50, 50, 100, 100) == (0, 0, 40, 45)
    assert fd._clip_box(80, 90, 50, 50, 100, 100) == (80, 90, 20, 10)


def test_crop_face_adds_margin_and_copies(face_image):
    det = FaceDetection(box=(100, 100, 100, 100), score=1.0)
    crop = crop_face(face_image, det, margin=0.2)
    assert crop.shape == (140, 140, 3)
    crop[:] = 0
    assert face_image[150, 150].any()  # original untouched


def test_crop_face_clipped_at_frame_edge(face_image):
    det = FaceDetection(box=(0, 0, 50, 50), score=1.0)
    assert crop_face(face_image, det, margin=0.5).shape == (75, 75, 3)


def test_crop_face_rejects_empty_box(face_image):
    with pytest.raises(ValueError):
        crop_face(face_image, FaceDetection(box=(10, 10, 0, 0), score=1.0))


def test_draw_detections_returns_new_image(yunet_detector, face_image):
    original = face_image.copy()
    out = draw_detections(face_image, yunet_detector.detect(face_image))
    assert np.array_equal(face_image, original)
    assert not np.array_equal(out, original)
    assert not np.array_equal(draw_detections(face_image, []), original)  # "No face detected" text


# ---- factory --------------------------------------------------------------

def test_factory_builds_requested_detector():
    assert isinstance(fd.create_face_detector("haar"), HaarFaceDetector)
    assert isinstance(fd.create_face_detector("yunet"), YuNetFaceDetector)
    with pytest.raises(ValueError):
        fd.create_face_detector("mtcnn")


def test_factory_falls_back_to_haar_when_model_unavailable(monkeypatch):
    import app.model_files as mf

    def fail(*_args, **_kwargs):
        raise mf.ModelDownloadError("offline")

    monkeypatch.setattr(mf, "ensure_model_file", fail)
    assert isinstance(fd.create_face_detector("yunet"), HaarFaceDetector)


def test_large_image_is_detected_on_a_smaller_copy(face_image):
    """Big photos are scaled down for detection; boxes and keypoints come back in full-size pixels."""
    from app.model_files import ensure_model_file

    big = cv2.resize(face_image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)     # 2048 px, face ~400 px
    detector = fd.YuNetFaceDetector(ensure_model_file("yunet"), max_side=640)
    (face,) = detector.detect(big)
    expected = tuple(4 * v for v in ASTRONAUT_FACE_BOX)
    assert iou(face.box, expected) > 0.5
    x, y, w, h = face.box
    for px, py in face.keypoints.values():          # eyes, nose, mouth inside the full-size box
        assert x <= px <= x + w and y <= py <= y + h
    assert face.score >= 0.9


def test_small_images_are_not_rescaled(face_image):
    from app.model_files import ensure_model_file

    a = fd.YuNetFaceDetector(ensure_model_file("yunet"), max_side=640).detect(face_image)
    b = fd.YuNetFaceDetector(ensure_model_file("yunet"), max_side=0).detect(face_image)
    assert [d.box for d in a] == [d.box for d in b]
