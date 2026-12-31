"""Centralized Streamlit Session State manager with explicit PipelineState transitions."""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import streamlit as st

import config
from application.container import create_model_repository
from domain.entities import PipelineState, RecognitionStatus

STATE_DEFAULTS: dict[str, Any] = {
    "application_initialized": False,
    "dataset_loaded": False,
    "dataset_statistics": None,
    "preprocessing_status": PipelineState.IDLE.value,
    "training_status": PipelineState.IDLE.value,
    "training_progress": 0.0,
    "training_stage_message": "Ready",
    "training_cancel_requested": False,
    "trained_model_available": False,
    "model_version": None,
    "uploaded_image": None,
    "uploaded_image_sig": None,
    "uploaded_image_name": None,
    "detected_faces": [],
    "recognition_results": [],
    "recognition_performed": False,
    "camera_image": None,
    "camera_image_sig": None,
    "camera_recognition_results": [],
    "camera_recognition_performed": False,
    "evaluation_results": None,
    "error_messages": [],
    "ui_theme": config.DEFAULT_THEME,
    "active_page": "overview",
    "session_attempts": 0,
    "session_member_hits": 0,
    "session_recognized_ids": [],
}


def init_app_state() -> None:
    """Safely initialize all required Session State keys once per user session."""
    for key, default in STATE_DEFAULTS.items():
        if key not in st.session_state:
            # Copy mutable containers so sessions never share mutable objects
            if isinstance(default, list):
                st.session_state[key] = list(default)
            elif isinstance(default, dict):
                st.session_state[key] = dict(default)
            else:
                st.session_state[key] = default

    # Sync lightweight model-availability flags from disk (never store mutable models in session_state)
    repo = create_model_repository()
    avail = repo.exists()
    st.session_state["trained_model_available"] = avail
    if avail:
        meta = repo.load_metadata()
        st.session_state["model_version"] = meta.model_version if meta else None
    else:
        st.session_state["model_version"] = None

    st.session_state["application_initialized"] = True


def set_pipeline_state(state: PipelineState, progress: float = 0.0, message: str = "") -> None:
    """Transition the centralized training state machine safely."""
    st.session_state["training_status"] = state.value
    st.session_state["training_progress"] = max(0.0, min(1.0, float(progress)))
    if message:
        st.session_state["training_stage_message"] = message
    if state == PipelineState.PREPROCESSING:
        st.session_state["preprocessing_status"] = state.value
    elif state == PipelineState.COMPLETED:
        st.session_state["preprocessing_status"] = PipelineState.COMPLETED.value


def get_pipeline_state() -> PipelineState:
    val = st.session_state.get("training_status", PipelineState.IDLE.value)
    try:
        return PipelineState(val)
    except ValueError:
        return PipelineState.IDLE


def add_error(message: str) -> None:
    errs: list[str] = list(st.session_state.get("error_messages", []))
    errs.append(str(message))
    st.session_state["error_messages"] = errs[-10:]


def clear_errors() -> None:
    st.session_state["error_messages"] = []


def clear_upload_results() -> None:
    """Reset uploaded-image recognition state cleanly."""
    st.session_state["uploaded_image"] = None
    st.session_state["uploaded_image_sig"] = None
    st.session_state["uploaded_image_name"] = None
    st.session_state["detected_faces"] = []
    st.session_state["recognition_results"] = []
    st.session_state["recognition_performed"] = False


def clear_camera_results() -> None:
    """Reset webcam recognition state cleanly."""
    st.session_state["camera_image"] = None
    st.session_state["camera_image_sig"] = None
    st.session_state["camera_recognition_results"] = []
    st.session_state["camera_recognition_performed"] = False


def register_uploaded_image(image_bytes: bytes, filename: str) -> bool:
    """Register an uploaded photo; clears old recognition results if the file changed."""
    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    sig = f"{filename}:{len(image_bytes)}:{digest}"
    if st.session_state.get("uploaded_image_sig") != sig:
        st.session_state["uploaded_image"] = image_bytes
        st.session_state["uploaded_image_sig"] = sig
        st.session_state["uploaded_image_name"] = filename
        st.session_state["detected_faces"] = []
        st.session_state["recognition_results"] = []
        st.session_state["recognition_performed"] = False
        return True
    return False


def register_camera_image(image_bytes: bytes) -> bool:
    """Register a newly captured webcam frame; clears old camera results if changed."""
    digest = hashlib.sha256(image_bytes).hexdigest()[:16]
    sig = f"cam:{len(image_bytes)}:{digest}"
    if st.session_state.get("camera_image_sig") != sig:
        st.session_state["camera_image"] = image_bytes
        st.session_state["camera_image_sig"] = sig
        st.session_state["camera_recognition_results"] = []
        st.session_state["camera_recognition_performed"] = False
        return True
    return False


def record_recognition_attempt(results: list[Any]) -> None:
    """Update real in-session KPI counters from actual recognition outcomes."""
    if not results:
        return
    attempts = int(st.session_state.get("session_attempts", 0))
    member_hits = int(st.session_state.get("session_member_hits", 0))
    seen: list[str] = list(st.session_state.get("session_recognized_ids", []))
    for res in results:
        attempts += 1
        if getattr(res, "status", None) in (RecognitionStatus.RECOGNIZED, RecognitionStatus.NEAR_MATCH):
            member_hits += 1
            ident = str(getattr(res, "predicted_identity", ""))
            if ident and ident not in seen:
                seen.append(ident)
    st.session_state["session_attempts"] = attempts
    st.session_state["session_member_hits"] = member_hits
    st.session_state["session_recognized_ids"] = seen


def set_model_updated(metadata: Optional[Any] = None) -> None:
    """Mark model ready in session state and clear cached resources/data."""
    st.session_state["trained_model_available"] = True
    if metadata is not None:
        st.session_state["model_version"] = getattr(metadata, "model_version", None)
    st.cache_resource.clear()
    st.cache_data.clear()
