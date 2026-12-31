"""Browser-compatible webcam capture helper for Streamlit."""

from __future__ import annotations

from typing import Optional

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np
import streamlit as st

from utils.image_utils import load_image_bgr, load_image_rgb


def capture_camera_frame(
    label: str = "Take a photo with your webcam",
    key: str = "webcam_capture",
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Capture an image using Streamlit's browser-compatible camera widget.

    Returns (rgb_image, bgr_image) when a photo is captured, else None.
    """
    camera_file = st.camera_input(label, key=key)
    if camera_file is None:
        return None
    raw_bytes = camera_file.getvalue()
    if not raw_bytes:
        return None
    rgb = load_image_rgb(raw_bytes)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return rgb, bgr


def probe_local_camera_device(device_index: int = 0) -> bool:
    """Optional non-blocking check if a local OpenCV camera index is reachable."""
    cap = cv2.VideoCapture(device_index)
    try:
        return bool(cap.isOpened())
    finally:
        cap.release()
