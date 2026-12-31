"""Read-only Group 1 student mapping loader (folder name -> roster record).

Reads `students.json` first (falling back to `student_roster.json` if present).
Never invents missing Student IDs or surnames.
"""

from __future__ import annotations

import json
from pathlib import Path

import config


def _read_mapping_file(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for folder, info in raw.items():
        if isinstance(info, dict):
            out[str(folder)] = {
                "student_id": str(info.get("Id", info.get("student_id", "")) or "").strip(),
                "full_name": str(info.get("Name", info.get("full_name", "")) or "").strip(),
                "no": str(info.get("NO", info.get("no", "")) or "").strip(),
                "group": str(info.get("Group", info.get("group", "")) or "").strip(),
            }
    return out


def load_student_roster(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load folder_name -> {'student_id': ..., 'full_name': ...} mapping."""
    if path is not None:
        return _read_mapping_file(path)
    primary = _read_mapping_file(config.STUDENTS_JSON_PATH)
    legacy = _read_mapping_file(config.STUDENT_ROSTER_PATH)
    if not primary:
        return legacy
    if not legacy:
        return primary
    # Merge: students.json wins when populated, otherwise keep legacy student_roster.json entry.
    merged = dict(legacy)
    for k, v in primary.items():
        prev = merged.get(k, {})
        merged[k] = {field: v.get(field, "") or prev.get(field, "") for field in ("student_id", "full_name", "no", "group")}
    return merged


def resolve_student_record(
    folder_name: str,
    roster: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """Return the roster row for a dataset folder, matching folder names case-insensitively."""
    data = roster if roster is not None else load_student_roster()
    entry = data.get(folder_name)
    if entry is None:
        entry = next((v for k, v in data.items() if k.casefold() == folder_name.casefold()), None)
    if entry is None:
        return {}
    return {
        "NO": entry.get("no", ""),
        "Name": entry.get("full_name", ""),
        "Id": entry.get("student_id", ""),
        "Group": entry.get("group", ""),
    }


def resolve_student_identity(folder_name: str, roster: dict[str, dict[str, str]] | None = None) -> tuple[str, str]:
    """Return (student_id, display_full_name) for a registered Group 1 folder name."""
    data = roster if roster is not None else load_student_roster()
    entry = data.get(folder_name)
    if entry is None:
        lower = folder_name.lower()
        for k, v in data.items():
            if k.lower() == lower:
                entry = v
                break
    default_name = folder_name[:1].upper() + folder_name[1:] if folder_name else ""
    if not entry:
        return "", default_name
    sid = entry.get("student_id", "").strip()
    fname = entry.get("full_name", "").strip() or default_name
    return sid, fname
