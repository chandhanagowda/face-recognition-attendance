"""Phase 1 tests: the libraries import and the configuration loads correctly."""
import importlib

import pytest

from app.check_environment import REQUIRED


@pytest.mark.parametrize(("module_name", "label"), REQUIRED)
def test_required_library_imports(module_name, label):
    importlib.import_module(module_name)


def test_settings_defaults():
    from app.config import PROJECT_ROOT, settings

    assert settings.models_dir.is_dir()
    assert settings.data_dir.is_dir()
    assert settings.database_url.startswith("sqlite:///")
    assert settings.camera_index >= 0
    assert (PROJECT_ROOT / "app").is_dir()


def test_settings_read_environment(monkeypatch):
    monkeypatch.setenv("CAMERA_INDEX", "2")
    import app.config as config

    importlib.reload(config)
    try:
        assert config.settings.camera_index == 2
    finally:
        monkeypatch.delenv("CAMERA_INDEX")
        importlib.reload(config)


def test_bad_integer_setting_gives_clear_error(monkeypatch):
    monkeypatch.setenv("CAMERA_INDEX", "webcam")
    import app.config as config

    with pytest.raises(ValueError, match="CAMERA_INDEX"):
        importlib.reload(config)
    monkeypatch.delenv("CAMERA_INDEX")
    importlib.reload(config)


def test_tensorflow_runs_a_computation():
    import tensorflow as tf

    assert float(tf.reduce_sum(tf.constant([1.0, 2.0, 3.0]))) == 6.0


def test_opencv_and_numpy_work_together():
    import cv2
    import numpy as np

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), (0, 255, 0), -1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (100, 100)
    assert gray[30, 30] > 0 and gray[80, 80] == 0
