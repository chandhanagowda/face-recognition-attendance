"""Phase 4 tests: alignment geometry, invariance to tilt and scale, and preprocessing."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.alignment.face_alignment import align_face, alignment_matrix, eye_line, preprocess_for_model
from app.landmarks.face_landmarks import FaceLandmarks, create_landmark_detector

SIZE = 160
RIGHT_EYE_TARGET = (0.35 * SIZE, 0.40 * SIZE)  # person's right eye -> image left
LEFT_EYE_TARGET = (0.65 * SIZE, 0.40 * SIZE)


@pytest.fixture(scope="module")
def landmarker():
    detector = create_landmark_detector()
    yield detector
    detector.close()


@pytest.fixture(scope="module")
def landmarks_for(landmarker, yunet_detector):
    """Detect -> landmarks for any image (largest face)."""
    def run(image):
        det = yunet_detector.detect(image)[0]
        lm = landmarker.detect_for_face(image, det)
        assert lm is not None
        return lm
    return run


def rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    h, w = image.shape[:2]
    return cv2.warpAffine(image, cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0), (w, h))


@pytest.fixture(scope="module")
def reference(face_image, landmarks_for):
    return align_face(face_image, landmarks_for(face_image))


# ---- geometry ---------------------------------------------------------------

def test_output_is_square_uint8_bgr(reference):
    assert reference.image.shape == (SIZE, SIZE, 3)
    assert reference.image.dtype == np.uint8


def test_eyes_land_exactly_on_targets(reference):
    right, left = reference.landmarks[468], reference.landmarks[473]  # iris centres
    assert right == pytest.approx(RIGHT_EYE_TARGET, abs=0.5)
    assert left == pytest.approx(LEFT_EYE_TARGET, abs=0.5)


def test_face_parts_in_sensible_places_after_alignment(reference):
    nose, chin, forehead = reference.landmarks[1], reference.landmarks[152], reference.landmarks[10]
    assert RIGHT_EYE_TARGET[0] < nose[0] < LEFT_EYE_TARGET[0]        # nose between the eyes
    assert forehead[1] < RIGHT_EYE_TARGET[1] < nose[1] < chin[1]     # top-to-bottom order
    assert 0 <= forehead[1] and chin[1] <= SIZE                      # whole face fits in the image


@pytest.mark.parametrize("tilt", [-30, -15, 15, 30])
def test_tilt_is_measured_and_removed(face_image, landmarks_for, reference, tilt):
    tilted = rotate(face_image, tilt)
    aligned = align_face(tilted, landmarks_for(tilted))
    # A positive cv2 angle turns the photo counter-clockwise, which raises the
    # right-hand eye, so the measured roll changes by -tilt relative to the original.
    assert aligned.roll_degrees - reference.roll_degrees == pytest.approx(-tilt, abs=3)
    # Eyes still land on the targets...
    assert aligned.landmarks[468] == pytest.approx(RIGHT_EYE_TARGET, abs=0.5)
    # ...and the aligned image looks like the untilted one.
    assert np.abs(aligned.image.astype(float) - reference.image).mean() < 12


def test_alignment_removes_most_tilt_difference(face_image, landmarks_for, reference, yunet_detector):
    """Compare against a plain resized crop, which keeps the tilt."""
    from app.detection.face_detector import crop_face

    tilted = rotate(face_image, 20)
    plain = lambda img: cv2.resize(crop_face(img, yunet_detector.detect(img)[0]), (SIZE, SIZE)).astype(float)
    unaligned_diff = np.abs(plain(tilted) - plain(face_image)).mean()
    aligned_diff = np.abs(align_face(tilted, landmarks_for(tilted)).image.astype(float) - reference.image).mean()
    assert aligned_diff < unaligned_diff / 3


@pytest.mark.parametrize("factor", [0.6, 1.5])
def test_scale_is_normalised(face_image, landmarks_for, reference, factor):
    resized = cv2.resize(face_image, None, fx=factor, fy=factor)
    aligned = align_face(resized, landmarks_for(resized))
    assert aligned.eye_distance == pytest.approx(reference.eye_distance * factor, rel=0.05)
    assert aligned.landmarks[473] == pytest.approx(LEFT_EYE_TARGET, abs=0.5)
    assert np.abs(aligned.image.astype(float) - reference.image).mean() < 12


def test_custom_output_size_and_eye_position(face_image, landmarks_for):
    aligned = align_face(face_image, landmarks_for(face_image), output_size=112, eye_x=0.3, eye_y=0.45)
    assert aligned.image.shape == (112, 112, 3)
    assert aligned.landmarks[468] == pytest.approx((0.3 * 112, 0.45 * 112), abs=0.5)


def test_eye_line_angle_sign():
    """Synthetic landmarks: only the two iris centres matter for the eye line."""
    points = np.zeros((478, 3), np.float32)
    points[468, :2] = (100, 100)   # person's right eye (image left)
    points[473, :2] = (150, 110)   # person's left eye, lower
    _, _, angle, dist = eye_line(FaceLandmarks(points))
    assert angle == pytest.approx(np.degrees(np.arctan2(10, 50)))
    assert dist == pytest.approx(np.hypot(50, 10))


# ---- errors -----------------------------------------------------------------

def _two_eyes(right, left) -> FaceLandmarks:
    points = np.zeros((478, 3), np.float32)
    points[468, :2], points[473, :2] = right, left
    return FaceLandmarks(points)


def test_coincident_eyes_rejected():
    with pytest.raises(ValueError, match="Eye landmarks"):
        alignment_matrix(_two_eyes((50, 50), (50, 50)))


@pytest.mark.parametrize("kwargs", [{"output_size": 10}, {"eye_x": 0.6}, {"eye_x": 0}, {"eye_y": 1.2}])
def test_invalid_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        alignment_matrix(_two_eyes((40, 50), (80, 50)), **kwargs)


def test_invalid_frame_rejected():
    with pytest.raises(ValueError):
        align_face(np.zeros((100, 100), np.uint8), _two_eyes((40, 50), (80, 50)))


def test_face_at_frame_edge_gets_black_border():
    frame = np.full((100, 100, 3), 200, np.uint8)
    aligned = align_face(frame, _two_eyes((2, 50), (30, 50)))  # eyes at the very left edge
    assert (aligned.image[:, :20] == 0).all()  # outside the frame -> black, no crash


# ---- preprocessing ------------------------------------------------------------

def test_standardize_gives_zero_mean_unit_std(reference):
    x = preprocess_for_model(reference.image, "standardize")
    assert x.dtype == np.float32 and x.shape == (SIZE, SIZE, 3)
    assert x.mean() == pytest.approx(0, abs=1e-4)
    assert x.std() == pytest.approx(1, abs=1e-3)


def test_standardize_removes_brightness_differences(reference):
    darker = (reference.image * 0.5).astype(np.uint8)
    diff = np.abs(preprocess_for_model(darker) - preprocess_for_model(reference.image)).mean()
    assert diff < 0.05  # same face, half the brightness -> almost identical model input


def test_flat_image_does_not_divide_by_zero():
    x = preprocess_for_model(np.zeros((SIZE, SIZE, 3), np.uint8))
    assert np.isfinite(x).all() and (x == 0).all()


@pytest.mark.parametrize(("mode", "low", "high"), [("minus_one_to_one", -1, 1), ("zero_to_one", 0, 1)])
def test_range_modes(mode, low, high):
    image = np.array([[[0, 128, 255]]], np.uint8)
    x = preprocess_for_model(image, mode)
    assert x.min() == pytest.approx(low) and x.max() == pytest.approx(high)


def test_bgr_is_converted_to_rgb():
    blue_bgr = np.zeros((4, 4, 3), np.uint8)
    blue_bgr[..., 0] = 255  # OpenCV: channel 0 is BLUE
    rgb = preprocess_for_model(blue_bgr, "zero_to_one")
    assert (rgb[..., 2] == 1).all() and (rgb[..., 0] == 0).all()  # RGB: blue is channel 2


def test_unknown_mode_and_bad_input_rejected(reference):
    with pytest.raises(ValueError):
        preprocess_for_model(reference.image, "magic")
    with pytest.raises(ValueError):
        preprocess_for_model(np.zeros((SIZE, SIZE), np.uint8))
