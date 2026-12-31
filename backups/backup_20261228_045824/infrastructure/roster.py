"""Read-only Group 1 student roster loader (maps folder name -> Student ID & Full Name).

Never invents missing Student IDs or full names. If an entry is blank in student_roster.json,
student_id is returned as "" and full_name falls back to the folder name.
"""

from __future__ import annotations

import json
from pathlib import Path

import config


def load_student_roster(path: Path = config.STUDENT_ROSTER_PATH) -> dict[str, dict[str, str]]:
    """Load folder_name -> {'student_id': ..., 'full_name': ...} mapping."""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    roster: dict[str, dict[str, str]] = {}
    for folder, info in raw.items():
        if isinstance(info, dict):
            roster[str(folder)] = {
                "student_id": str(info.get("student_id", "") or "").strip(),
                "full_name": str(info.get("full_name", "") or "").strip(),
            }
    return roster


def resolve_student_identity(folder_name: str, roster: dict[str, dict[str, str]] | None = None) -> tuple[str, str]:
    """Return (student_id, display_full_name) for a registered folder name."""
    data = roster if roster is not None else load_student_roster()
    entry = data.get(folder_name)
    if entry is None:
        # Case-insensitive fallback lookup
        lower = folder_name.lower()
        for k, v in data.items():
            if k.lower() == lower:
                entry = v
                break
    if not entry:
        return "", folder_name
    sid = entry.get("student_id", "").strip()
    fname = entry.get("full_name", "").strip() or folder_name
    return sid, fname
