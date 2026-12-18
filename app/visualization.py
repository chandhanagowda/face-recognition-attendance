"""Draw recognition decisions on a frame (used by the demos and the dashboard)."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {"Granted": (0, 180, 0), "Denied": (0, 0, 220), "Checking...": (0, 190, 255)}  # BGR, by access


def _color(d) -> tuple[int, int, int]:
    """Green only when access is granted: a recognised face that is not yet live stays orange,
    one that failed liveness turns red."""
    return COLORS[d.access]


def draw_decisions(frame: np.ndarray, decisions) -> np.ndarray:
    """Box per face, with a text panel: name / Unknown Person, similarity, access."""
    out = frame.copy()
    for d in decisions:
        x, y, w, h = d.face.detection.box
        color = _color(d)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        lines = d.lines
        line_h, pad = 18, 4
        panel_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in lines) + 2 * pad
        top = y + h + 2 if y + h + len(lines) * line_h + pad < out.shape[0] else max(0, y - len(lines) * line_h - pad)
        cv2.rectangle(out, (x, top), (x + panel_w, top + len(lines) * line_h + pad), color, -1)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (x + pad, top + (i + 1) * line_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return out
