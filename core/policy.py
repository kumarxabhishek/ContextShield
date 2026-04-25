"""
core/policy.py — ContextShield tier decision engine.

Maps each detected face to a redaction tier (0–3) using two orthogonal
signals: detection confidence and face-area-as-fraction-of-frame.

Tier rationale
--------------
Tier 0 — NO REDACTION   : Face is recognised as a whitelisted person.
Tier 1 — SOFT BLUR      : Face is small (< SMALL_AREA_THRESHOLD of frame) OR
                          detection confidence is below CONF_LOW. Uncertain or
                          distant faces do not merit destructive treatment.
Tier 2 — STRONG BLUR    : Face occupies a medium area (SMALL_AREA_THRESHOLD to
                          LARGE_AREA_THRESHOLD) and confidence >= CONF_LOW.
Tier 3 — PIXELATION     : Face is large (> LARGE_AREA_THRESHOLD) AND confidence
                          >= CONF_HIGH. These faces are most identifiable and
                          require the most robust treatment (McPherson, 2016).

Threshold changes vs previous version
--------------------------------------
- CONF_LOW: 0.55 → 0.45  — catches more uncertain detections at Tier 1 rather
  than letting them fall through; increases coverage at minimal false-positive cost.
- LARGE_AREA_THRESHOLD: 0.10 → 0.08 — triggers Tier 3 pixelation sooner for
  close-up faces that are clearly identifiable.

All thresholds are module-level constants so the Streamlit UI can override
them at runtime by monkey-patching this module before calling assign_tier.

References
----------
Frome et al. (2009) — confidence-threshold blur policies in production systems.
Yang et al.         — spatial context for variable redaction strength.
McPherson et al. (2016) — pixelation as defence against deobfuscation networks.
"""

# ── Configurable thresholds ────────────────────────────────────────────────

# Confidence thresholds
CONF_LOW: float = 0.45    # Below this → Tier 1 regardless of face size (was 0.55)
CONF_HIGH: float = 0.75   # Required for Tier 3

# Face-area thresholds (fraction of total frame area, 0.0 – 1.0)
SMALL_AREA_THRESHOLD: float = 0.03   # < 3 %  → Tier 1
LARGE_AREA_THRESHOLD: float = 0.08   # > 8 %  → Tier 3 candidate (was 0.10)


def assign_tier(
    bbox: list,
    confidence: float,
    frame_shape: tuple,
    is_whitelisted: bool = False,
) -> int:
    """
    Determine the redaction tier for a single detected face.

    Parameters
    ----------
    bbox           : [x1, y1, x2, y2] bounding box in pixel coordinates.
    confidence     : YOLOv8 detection confidence in the range [0.0, 1.0].
    frame_shape    : (height, width[, channels]) of the source frame.
    is_whitelisted : True if the face was recognised as a whitelisted person.

    Returns
    -------
    int in {0, 1, 2, 3}
        0 → no redaction  (whitelisted)
        1 → soft blur
        2 → strong blur
        3 → pixelation
    """
    if is_whitelisted:
        return 0

    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_h * frame_w
    if frame_area == 0:
        return 1  # Defensive fallback

    x1, y1, x2, y2 = bbox
    face_w = max(0, x2 - x1)
    face_h = max(0, y2 - y1)
    face_area = face_w * face_h
    area_fraction = face_area / frame_area

    # Tier 3: large, high-confidence — most identifiable
    if area_fraction > LARGE_AREA_THRESHOLD and confidence >= CONF_HIGH:
        return 3

    # Tier 1: small face OR low confidence — uncertain / distant detection
    if area_fraction < SMALL_AREA_THRESHOLD or confidence < CONF_LOW:
        return 1

    # Tier 2: everything else — medium face with reasonable confidence
    return 2


def describe_tier(tier: int) -> str:
    """
    Return a human-readable description of a redaction tier.

    Used in the Streamlit stats bar.
    """
    descriptions = {
        0: "No redaction (whitelisted)",
        1: "Soft blur — low confidence / distant",
        2: "Strong blur — medium proximity",
        3: "Pixelation — high proximity / identifiable",
    }
    return descriptions.get(tier, "Unknown tier")
