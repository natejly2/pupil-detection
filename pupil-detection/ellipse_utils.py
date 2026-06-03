"""Shared pupil ellipse helpers for labeling, training, and inference."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

ELLIPSE_KEYS = ("cx", "cy", "a", "b", "angle_deg")


def round2(value: float) -> float:
    return round(float(value), 2)


def normalize_ellipse_axes(ellipse_px: np.ndarray) -> np.ndarray:
    """Return [cx, cy, major_radius, minor_radius, major_axis_angle_deg]."""
    cx, cy, a, b, angle_deg = np.asarray(ellipse_px, dtype=np.float32).reshape(-1)
    if b > a:
        a, b = b, a
        angle_deg += 90.0
    angle_deg = float(angle_deg) % 180.0
    return np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32)


def ellipse_dict_from_vector(ellipse_px: np.ndarray) -> dict:
    ellipse_px = normalize_ellipse_axes(ellipse_px)
    return {key: round2(value) for key, value in zip(ELLIPSE_KEYS, ellipse_px)}


def fit_ellipse_from_mask(mask: np.ndarray) -> Optional[dict]:
    """Fit an OpenCV ellipse to the largest contour in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    pts = max(contours, key=cv2.contourArea)
    if len(pts) < 5:
        return None

    (cx, cy), (full_w, full_h), angle_deg = cv2.fitEllipse(pts)
    return ellipse_dict_from_vector(
        np.asarray([cx, cy, full_w / 2.0, full_h / 2.0, angle_deg], dtype=np.float32)
    )


def normalize_ellipse(
    ellipse_px: np.ndarray,
    image_size: int,
) -> np.ndarray:
    """Map pixel ellipse params to normalized training targets in [0, 1]."""
    scale = max(image_size - 1, 1)
    cx, cy, a, b, angle_deg = ellipse_px.astype(np.float32)
    return np.asarray(
        [
            np.clip(cx / scale, 0.0, 1.0),
            np.clip(cy / scale, 0.0, 1.0),
            np.clip(a / scale, 0.0, 1.0),
            np.clip(b / scale, 0.0, 1.0),
            np.clip(angle_deg / 180.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def ellipse_px_to_padded_norm(
    cx: float,
    cy: float,
    a: float,
    b: float,
    angle_deg: float,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Convert eye-crop pixel ellipse to normalized padded-square training targets."""
    cx, cy, a, b, angle_deg = normalize_ellipse_axes(
        np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32)
    )
    size = max(src_w, src_h)
    pad_x = (size - src_w) // 2
    pad_y = (size - src_h) // 2
    scale = max(size - 1, 1)
    a_norm, b_norm = a / scale, b / scale
    if b_norm > a_norm:
        a_norm, b_norm = b_norm, a_norm
        angle_deg = (float(angle_deg) + 90.0) % 180.0
    return np.asarray(
        [
            np.clip((cx + pad_x) / scale, 0.0, 1.0),
            np.clip((cy + pad_y) / scale, 0.0, 1.0),
            np.clip(a_norm, 0.0, 1.0),
            np.clip(b_norm, 0.0, 1.0),
            np.clip(angle_deg / 180.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def padded_norm_to_ellipse_px(
    ellipse_norm: np.ndarray,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Inverse of ``ellipse_px_to_padded_norm`` (eye-crop pixel coords)."""
    cx_n, cy_n, a_n, b_n, ang_n = np.asarray(ellipse_norm, dtype=np.float32).reshape(-1)
    size = max(src_w, src_h)
    pad_x = (size - src_w) // 2
    pad_y = (size - src_h) // 2
    scale = max(size - 1, 1)
    cx = float(cx_n) * scale - pad_x
    cy = float(cy_n) * scale - pad_y
    a = float(a_n) * scale
    b = float(b_n) * scale
    angle_deg = float(ang_n) * 180.0
    return normalize_ellipse_axes(np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32))


def draw_ellipse_bgr(
    frame_bgr: np.ndarray,
    ellipse_px: np.ndarray,
    *,
    color=(0, 220, 0),
    thickness: int = 2,
    draw_center: bool = True,
) -> np.ndarray:
    """Draw ellipse on BGR image using semi-axis lengths."""
    cx, cy, a, b, angle = np.asarray(ellipse_px, dtype=np.float32).reshape(-1)
    center = (int(round(float(cx))), int(round(float(cy))))
    axes = (max(1, int(round(float(a)))), max(1, int(round(float(b)))))
    cv2.ellipse(
        frame_bgr,
        center,
        axes,
        float(angle),
        0,
        360,
        color,
        thickness,
        cv2.LINE_AA,
    )
    if draw_center:
        cv2.circle(frame_bgr, center, max(1, thickness + 1), color, -1, cv2.LINE_AA)
    return frame_bgr
