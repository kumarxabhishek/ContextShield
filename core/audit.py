"""
core/audit.py — ContextShield audit logger.

Logs every redaction event to a CSV file for accountability and review.
Each row records the frame, face location, detection confidence, and the
tier of redaction that was applied.
"""

import csv
import os
from datetime import datetime

AUDIT_LOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "audit_log.csv")

AUDIT_HEADERS = [
    "timestamp",
    "frame_number",
    "face_index",
    "bbox_x1",
    "bbox_y1",
    "bbox_w",
    "bbox_h",
    "confidence",
    "tier_applied",
    "is_whitelisted",
]


def _ensure_log_exists():
    """Create the audit log file with headers if it does not exist."""
    os.makedirs(os.path.dirname(os.path.abspath(AUDIT_LOG_PATH)), exist_ok=True)
    if not os.path.exists(AUDIT_LOG_PATH):
        with open(AUDIT_LOG_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(AUDIT_HEADERS)


def log_redaction(
    frame_number: int,
    face_index: int,
    bbox: list,
    confidence: float,
    tier_applied: int,
    is_whitelisted: bool,
) -> None:
    """
    Append a single redaction event to the audit log CSV.

    Parameters
    ----------
    frame_number   : Sequential frame counter for this session.
    face_index     : Index of the face within the current frame.
    bbox           : [x1, y1, x2, y2] bounding box in pixel coordinates.
    confidence     : Detection confidence from YOLOv8 (0.0 – 1.0).
    tier_applied   : Redaction tier assigned by the policy engine (0–3).
    is_whitelisted : Whether the face was recognised as a whitelisted person.
    """
    _ensure_log_exists()
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    row = [
        datetime.utcnow().isoformat(timespec="milliseconds"),
        frame_number,
        face_index,
        x1,
        y1,
        w,
        h,
        round(float(confidence), 4),
        tier_applied,
        int(is_whitelisted),
    ]
    with open(AUDIT_LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def read_audit_log() -> str:
    """
    Return the full contents of the audit log as a UTF-8 string.

    Returns an empty CSV (headers only) if the file does not yet exist.
    """
    _ensure_log_exists()
    with open(AUDIT_LOG_PATH, "r", newline="") as f:
        return f.read()


def clear_audit_log() -> None:
    """Overwrite the audit log with only the header row."""
    os.makedirs(os.path.dirname(os.path.abspath(AUDIT_LOG_PATH)), exist_ok=True)
    with open(AUDIT_LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(AUDIT_HEADERS)
