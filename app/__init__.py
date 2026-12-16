"""AI-based face recognition and secure attendance system."""
import os

# These must be set BEFORE TensorFlow is imported anywhere, so they live here: this file
# runs first whenever any `app.*` module is imported. setdefault() keeps any value the
# user sets in their own environment.
#
# TF_ENABLE_ONEDNN_OPTS=0: TensorFlow's oneDNN (Intel maths library) path was measured to
# make convolutions ~250x slower on the development machine with TF 2.22 (one 3x3 conv:
# 902 ms with oneDNN vs 3.7 ms without; the whole FaceNet: 6.2 s vs 38 ms per face).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
# Hide TensorFlow's C++ start-up messages (warnings and errors still show).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
