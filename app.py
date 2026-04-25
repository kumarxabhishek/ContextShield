"""
app.py — ContextShield Streamlit frontend.

Industrial Control Room / Security Operations aesthetic.
Dark, dense, precise. Like Final Cut Pro met a network operations dashboard.

Performance architecture
------------------------
- Frame skipping: if the processing deadline is missed, the stale frame is
  dropped and the next camera frame is read immediately.  This keeps the
  displayed feed locked to wall-clock time rather than accumulating lag.
- Metric throttle: live metric widgets (m1/m2/m3) are only updated every
  METRIC_UPDATE_EVERY frames to avoid excess Streamlit DOM patches per loop.
- Async audit log: redaction events are buffered in memory and flushed to disk
  every AUDIT_FLUSH_EVERY frames, eliminating per-frame disk I/O from the
  hot render loop.
- Deadline sleep: uses absolute deadline timestamps (next_deadline) rather
  than subtracting elapsed time, so a slow frame does not cause the next
  frame to sleep at all.
"""

import os
import time
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Local imports ──────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from core import audit, redactor, policy
from core.audit import log_redaction, read_audit_log, clear_audit_log
from core.redactor import apply_redaction
from core.policy import assign_tier
from core.whitelist import WhitelistRecogniser

# ── Performance constants ──────────────────────────────────────────────────
TARGET_FPS: int = 20
FRAME_INTERVAL: float = 1.0 / TARGET_FPS
# Only push metric widget updates every N frames (reduces DOM patches)
METRIC_UPDATE_EVERY: int = 5
# Flush buffered audit entries to disk every N frames
AUDIT_FLUSH_EVERY: int = 30

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CONTEXTSHIELD",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

:root {
    --bg-primary: #0e0e0e;
    --bg-surface: #161616;
    --bg-elevated: #1f1f1f;
    --accent: #e8ff47;
    --accent-dim: #b8cc30;
    --text-primary: #f0f0f0;
    --text-secondary: #888888;
    --border: #2a2a2a;
    --tier1: #f5c842;
    --tier2: #f58c42;
    --tier3: #f54242;
    --tier0: #42f575;
}

/* ── Global reset — safe selectors only, never [class*="css"] ── */
html, body {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
}
/* Streamlit main containers */
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main .block-container {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * {
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Sidebar labels uppercase monospace ── */
.sidebar-label {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--text-secondary) !important;
    margin-bottom: 4px !important;
    display: block;
}

/* ── Headers with accent left border ── */
h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 500 !important;
    letter-spacing: -0.02em;
}
.section-header {
    border-left: 2px solid var(--accent);
    padding-left: 12px;
    margin: 20px 0 12px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-secondary);
}

/* ── App title ── */
.app-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    font-weight: 400;
    color: var(--text-primary);
    line-height: 1.6;
    margin-bottom: 20px;
}
.app-title .name {
    font-size: 18px;
    font-weight: 600;
    color: var(--accent);
    letter-spacing: 0.08em;
}
.app-title .divider {
    color: var(--border);
    font-size: 11px;
    letter-spacing: 0.05em;
}
.app-title .sub {
    font-size: 11px;
    color: var(--text-secondary);
    letter-spacing: 0.06em;
}

/* ── Video feed border ── */
.video-frame {
    border: 1px solid var(--accent) !important;
    padding: 4px !important;
    background: var(--bg-elevated) !important;
    display: inline-block;
}

/* ── Stats bar ── */
.stats-bar {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    gap: 32px;
    align-items: center;
    margin-top: 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
}
.stat-item { display: flex; flex-direction: column; gap: 2px; }
.stat-label { color: var(--text-secondary); font-size: 9px; letter-spacing: 0.12em; text-transform: uppercase; }
.stat-value { color: var(--text-primary); font-size: 14px; font-weight: 500; }
.stat-accent { color: var(--accent); }

/* ── Tier pills ── */
.tier-pill {
    display: inline-block;
    padding: 2px 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    border-radius: 0;
    margin-right: 4px;
    letter-spacing: 0.06em;
}
.t0 { background: #0d2e18; color: var(--tier0); border: 1px solid #1a4d2a; }
.t1 { background: #2e2505; color: var(--tier1); border: 1px solid #4d3e08; }
.t2 { background: #2e1805; color: var(--tier2); border: 1px solid #4d2c08; }
.t3 { background: #2e0505; color: var(--tier3); border: 1px solid #4d0808; }

/* ── Buttons — clean terminal command style, zero emoji ── */
.stButton > button {
    border-radius: 0 !important;
    border: 1px solid var(--accent) !important;
    background: transparent !important;
    color: var(--accent) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    padding: 6px 18px !important;
    transition: background 0.12s ease, color 0.12s ease !important;
    box-shadow: none !important;
}
.stButton > button:hover {
    background: var(--accent) !important;
    color: #0e0e0e !important;
    box-shadow: 0 0 8px rgba(232,255,71,0.25) !important;
}
.stButton > button:active {
    background: var(--accent-dim) !important;
    color: #0e0e0e !important;
}

/* ── Danger / secondary buttons (stop / clear) ── */
.btn-danger > button {
    border-color: var(--tier3) !important;
    color: var(--tier3) !important;
}
.btn-danger > button:hover {
    background: var(--tier3) !important;
    color: #0e0e0e !important;
    box-shadow: 0 0 8px rgba(245,66,66,0.25) !important;
}

/* ── Select box ── */
.stSelectbox > div > div {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0 !important;
    color: var(--text-primary) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Sliders — theme primaryColor handles fill/thumb, just style label ── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    border-color: var(--accent) !important;
}

/* ── Checkboxes — label typography only; tick + fill from config.toml ── */
.stCheckbox label, .stCheckbox span {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.06em !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase !important;
    background: transparent !important;
}

/* ── Metric ── */
[data-testid="stMetric"] {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    padding: 10px 14px !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 9px !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: var(--text-secondary) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 20px !important;
    color: var(--accent) !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 12px 0 !important; }

/* ── Info / warning boxes ── */
.stAlert {
    border-radius: 0 !important;
    border-left: 3px solid var(--accent) !important;
    background: var(--bg-elevated) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
}

/* ── Download button ── */
.stDownloadButton > button {
    border-radius: 0 !important;
    border: 1px solid var(--text-secondary) !important;
    background: transparent !important;
    color: var(--text-secondary) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
.stDownloadButton > button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 1px dashed var(--border) !important;
    border-radius: 0 !important;
    background: var(--bg-elevated) !important;
}

/* ── Enrolment section ── */
.enroll-box {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    padding: 14px;
    margin-top: 8px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border); }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ── Session state initialisation ───────────────────────────────────────────
def _init_state():
    defaults = {
        "frame_count": 0,
        "total_redactions": 0,
        "tier_counts": {0: 0, 1: 0, 2: 0, 3: 0},
        "running": False,
        "enroll_mode": False,
        "enrolled": False,
        "show_photo_enroll": False,
        "show_enrolled_faces": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ── Cached model loader ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_detector():
    """Load YOLOv8 face detector once and cache across sessions."""
    from core.detector import load_detector
    return load_detector()


@st.cache_resource(show_spinner=False)
def get_whitelist() -> WhitelistRecogniser:
    """Load (or initialise) the whitelist recogniser once."""
    return WhitelistRecogniser()


def enroll_from_photos(uploaded_files: list) -> tuple:
    """
    Run face detection on each uploaded image and enroll detected crops into
    the whitelist recogniser.

    Parameters
    ----------
    uploaded_files : List of Streamlit UploadedFile objects (jpg / png / etc.).

    Returns
    -------
    (n_enrolled, n_photos, n_no_face) — counts for the status message.
    """
    from core.detector import detect_faces
    import io

    model     = get_detector()
    recogniser = get_whitelist()

    all_crops: list = []
    n_no_face: int  = 0

    for uf in uploaded_files:
        # Decode uploaded bytes → BGR numpy array
        raw = np.frombuffer(uf.read(), np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            n_no_face += 1
            continue

        faces = detect_faces(model, img, conf_threshold=0.30)
        got_crop = False
        for face in faces:
            x1, y1, x2, y2 = [int(v) for v in face["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                all_crops.append(crop)
                got_crop = True

        if not got_crop:
            n_no_face += 1

    if not all_crops:
        return 0, len(uploaded_files), n_no_face

    n_enrolled = recogniser.enroll_from_crops(all_crops)
    return n_enrolled, len(uploaded_files), n_no_face


# ── Helpers ────────────────────────────────────────────────────────────────
def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV frame to RGB for Streamlit display."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def process_frame(
    frame: np.ndarray,
    model,
    recogniser: WhitelistRecogniser,
    conf_threshold: float,
    whitelist_enabled: bool,
    show_indicators: bool,
    whitelist_tolerance: float = 100.0,
) -> tuple:
    """
    Run the full ContextShield pipeline on a single frame.

    Returns (processed_frame, face_dicts_with_tier) where each dict has
    keys: bbox, confidence, tier, is_whitelisted.
    """
    from core.detector import detect_faces

    faces = detect_faces(model, frame, conf_threshold=conf_threshold)
    results = []
    
    clean_frame = frame.copy()

    for face in faces:
        bbox = face["bbox"]
        confidence = face["confidence"]

        wl = False
        if whitelist_enabled and recogniser.is_trained:
            wl = recogniser.is_whitelisted(clean_frame, bbox, threshold=whitelist_tolerance)

        # Update policy thresholds from sidebar values (already set)
        tier = assign_tier(bbox, confidence, frame.shape, is_whitelisted=wl)

        frame = apply_redaction(frame, bbox, tier, show_indicators=show_indicators)
        results.append({
            "bbox": bbox,
            "confidence": confidence,
            "tier": tier,
            "is_whitelisted": wl,
        })

    return frame, results


def update_stats(results: list):
    """Accumulate per-frame results into session-level counters."""
    st.session_state.frame_count += 1
    for r in results:
        t = r["tier"]
        if t != 0:  # tier 0 = no redaction applied
            st.session_state.total_redactions += 1
        st.session_state.tier_counts[t] = st.session_state.tier_counts.get(t, 0) + 1


def render_stats_bar(results: list):
    """Render the live status readout below the video feed."""
    tc = st.session_state.tier_counts
    faces_this_frame = len(results)
    html = f"""
    <div class="stats-bar">
        <div class="stat-item">
            <span class="stat-label">Faces / Frame</span>
            <span class="stat-value">{faces_this_frame}</span>
        </div>
        <div class="stat-item">
            <span class="stat-label">Total Redactions</span>
            <span class="stat-value stat-accent">{st.session_state.total_redactions}</span>
        </div>
        <div class="stat-item">
            <span class="stat-label">Frames Processed</span>
            <span class="stat-value">{st.session_state.frame_count}</span>
        </div>
        <div class="stat-item">
            <span class="stat-label">Tier Breakdown</span>
            <span class="stat-value">
                <span class="tier-pill t0">T0·{tc.get(0,0)}</span>
                <span class="tier-pill t1">T1·{tc.get(1,0)}</span>
                <span class="tier-pill t2">T2·{tc.get(2,0)}</span>
                <span class="tier-pill t3">T3·{tc.get(3,0)}</span>
            </span>
        </div>
    </div>
    """
    return html


# ── Sidebar ────────────────────────────────────────────────────────────────
def build_sidebar():
    with st.sidebar:
        st.markdown(
            '<div class="app-title">'
            '<div class="name">CONTEXTSHIELD</div>'
            '<div class="divider">──────────────────────────</div>'
            '<div class="sub">Privacy redaction engine &nbsp;//&nbsp; v1.0</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-header">INPUT SOURCE</div>', unsafe_allow_html=True)
        mode = st.selectbox(
            "Mode",
            ["Live Webcam", "Video File"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('<div class="section-header">REDACTION POLICY</div>', unsafe_allow_html=True)

        conf_threshold = st.slider(
            "Confidence threshold",
            min_value=0.3,
            max_value=0.9,
            value=float(policy.CONF_LOW),
            step=0.05,
            help="Detections below this confidence are treated as low-confidence (Tier 1).",
        )
        pixelation_pct = st.slider(
            "Pixelation area threshold (%)",
            min_value=5,
            max_value=20,
            value=int(policy.LARGE_AREA_THRESHOLD * 100),
            step=1,
            help="Faces occupying this % of frame area trigger Tier 3 pixelation.",
        )

        # Push threshold changes into the policy module
        policy.CONF_LOW = conf_threshold
        policy.LARGE_AREA_THRESHOLD = pixelation_pct / 100.0

        st.markdown("---")
        st.markdown('<div class="section-header">DISPLAY</div>', unsafe_allow_html=True)
        show_indicators = st.checkbox("Show tier indicators", value=True)

        st.markdown("---")
        st.markdown('<div class="section-header">WHITELIST</div>', unsafe_allow_html=True)
        whitelist_enabled = st.checkbox("Enable face whitelist", value=True)

        whitelist_tolerance = st.slider(
            "Whitelist tolerance",
            min_value=60,
            max_value=150,
            value=100,
            step=5,
            help="Higher values are more lenient (recognizes you easily but may false-positive).",
        )

        recogniser = get_whitelist()
        wl_status = "TRAINED" if recogniser.is_trained else "NOT ENROLLED"
        wl_colour = "#42f575" if recogniser.is_trained else "#888888"
        st.markdown(
            f'<span style="font-family:IBM Plex Mono;font-size:10px;color:{wl_colour};">'
            f'● STATUS: {wl_status}</span>',
            unsafe_allow_html=True,
        )

        if st.button("ENROLL FACE"):
            st.session_state.enroll_mode = not st.session_state.enroll_mode

        # ── Photo-based enrollment — toggle button (no expander) ─────────────
        show_pe = st.session_state.get("show_photo_enroll", False)
        pe_label = "HIDE PHOTO UPLOAD" if show_pe else "ENROLL FROM PHOTOS"
        if st.button(pe_label, key="toggle_photo_enroll"):
            st.session_state.show_photo_enroll = not show_pe
            st.rerun()

        if st.session_state.get("show_photo_enroll"):
            st.markdown(
                '<div style="background:var(--bg-elevated);border:1px solid var(--border);'
                'padding:10px 12px;margin-top:4px;">'
                '<span style="font-family:IBM Plex Mono;font-size:9px;'
                'letter-spacing:0.08em;color:#555555;">'
                'Upload clear front-facing photos. Multiple images improve accuracy.'
                '</span></div>',
                unsafe_allow_html=True,
            )
            photo_files = st.file_uploader(
                "Face photos",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                label_visibility="visible",
                key="photo_uploader",
            )
            if photo_files:
                n_photos = len(photo_files)
                if st.button(f"ENROLL {n_photos} PHOTO{'S' if n_photos != 1 else ''}",
                             key="do_photo_enroll"):
                    with st.spinner("Detecting faces in photos…"):
                        n_crops, n_total, n_miss = enroll_from_photos(photo_files)
                    if n_crops > 0:
                        st.session_state.show_photo_enroll = False
                        st.success(f"Enrolled {n_crops} crops from "
                                   f"{n_total - n_miss}/{n_total} photos.")
                        st.rerun()
                    else:
                        st.error("No faces detected. Use clear, front-facing images.")

        if recogniser.is_trained:
            if st.button("CLEAR WHITELIST"):
                recogniser.reset()
                st.rerun()

            # ── Enrolled faces viewer — toggle button (no expander) ─────────
            face_paths = recogniser.get_enrolled_face_paths()
            if face_paths:
                show_ef = st.session_state.get("show_enrolled_faces", False)
                ef_label = f"HIDE FACES" if show_ef else f"VIEW FACES  [{len(face_paths)}]"
                if st.button(ef_label, key="toggle_enrolled_faces"):
                    st.session_state.show_enrolled_faces = not show_ef
                    st.rerun()

                if st.session_state.get("show_enrolled_faces"):
                    st.markdown(
                        '<span style="font-family:IBM Plex Mono;font-size:9px;'
                        'letter-spacing:0.08em;color:#555555;">'
                        'REMOVE to delete a face and retrain.</span>',
                        unsafe_allow_html=True,
                    )
                    # 2-column thumbnail grid
                    col_a, col_b = st.columns(2)
                    for i, fpath in enumerate(face_paths):
                        img_bgr = cv2.imread(fpath)
                        if img_bgr is None:
                            continue
                        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                        col = col_a if i % 2 == 0 else col_b
                        with col:
                            st.image(img_rgb, use_container_width=True)
                            btn_key = f"rm_face_{i}_{os.path.basename(fpath)}"
                            if st.button("REMOVE", key=btn_key):
                                remaining = recogniser.remove_face(fpath)
                                st.rerun()


        st.markdown("---")
        st.markdown('<div class="section-header">AUDIT LOG</div>', unsafe_allow_html=True)
        if st.button("CLEAR LOG"):
            clear_audit_log()
            st.session_state.tier_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            st.session_state.total_redactions = 0
            st.session_state.frame_count = 0

        audit_csv = read_audit_log()
        st.download_button(
            label="DOWNLOAD AUDIT LOG",
            data=audit_csv,
            file_name="contextshield_audit.csv",
            mime="text/csv",
        )

    return mode, conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance


# ── Enrolment flow ─────────────────────────────────────────────────────────
def enrollment_flow():
    """Capture 5 webcam frames at 1-second intervals and train LBPH on face crops."""
    from core.detector import detect_faces

    recogniser = get_whitelist()
    model = get_detector()

    st.markdown(
        '<div class="section-header">FACE ENROLMENT</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-family:IBM Plex Mono;font-size:11px;color:#888;">'
        'Position your face clearly in front of the webcam. '
        '5 frames will be captured at 1-second intervals.</p>',
        unsafe_allow_html=True,
    )

    feed_placeholder = st.empty()
    status_placeholder = st.empty()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open webcam for enrolment.")
        st.session_state.enroll_mode = False
        return

    # Collect face-region crops (not full frames) so LBPH training matches inference.
    face_crops: list = []
    try:
        for i in range(5):
            status_placeholder.markdown(
                f'<p style="font-family:IBM Plex Mono;font-size:12px;color:#e8ff47;">'
                f'Capturing frame {i+1}/5 — keep still…</p>',
                unsafe_allow_html=True,
            )
            ret, frame = cap.read()
            if not ret:
                continue

            # Detect faces and extract crops — same pipeline used at inference time
            faces = detect_faces(model, frame, conf_threshold=0.35)
            annotated = frame.copy()
            frame_got_crop = False
            
            largest_face = None
            max_area = 0
            for face in faces:
                x1, y1, x2, y2 = [int(v) for v in face["bbox"]]
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    largest_face = face
                    
            if largest_face:
                x1, y1, x2, y2 = [int(v) for v in largest_face["bbox"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    face_crops.append(crop)
                    frame_got_crop = True
                # Draw a green box on the preview so user can see it's detected
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (87, 245, 66), 2)
                cv2.putText(annotated, f"DETECTED ({i+1}/5)", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (87, 245, 66), 1, cv2.LINE_AA)

            if len(faces) > 1:
                cv2.putText(annotated, "WARNING: MULTIPLE FACES", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (66, 200, 245), 2, cv2.LINE_AA)

            if not frame_got_crop:
                # No face found — warn but keep going, user may shift position
                cv2.putText(annotated, "NO FACE DETECTED", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (66, 66, 245), 2, cv2.LINE_AA)

            feed_placeholder.image(bgr_to_rgb(annotated), channels="RGB", use_container_width=True)
            time.sleep(1.0)
    finally:
        cap.release()

    if face_crops:
        try:
            n = recogniser.enroll_from_crops(face_crops)
            status_placeholder.markdown(
                f'<p style="font-family:IBM Plex Mono;font-size:12px;color:#42f575;">'
                f'ENROLLED — {n} face crops ({n * 4} augmented samples). '
                f'Whitelist active — your face will no longer be redacted.</p>',
                unsafe_allow_html=True,
            )
            time.sleep(2)
        except Exception as exc:
            status_placeholder.error(f"Enrolment failed: {exc}")
    else:
        status_placeholder.markdown(
            '<p style="font-family:IBM Plex Mono;font-size:12px;color:#f54242;">'
            'NO FACES DETECTED in any of the 5 frames. Ensure good lighting and '
            'that your face is clearly visible, then try again.</p>',
            unsafe_allow_html=True,
        )
        time.sleep(3)

    st.session_state.enroll_mode = False
    st.rerun()


# ── Live webcam loop ───────────────────────────────────────────────────────
def webcam_loop(conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance):
    """
    Stream and process the webcam feed in real time.

    Anti-stutter architecture:
    - Absolute-deadline scheduling: we compute `next_deadline` once per frame
      and sleep only the remaining time.  If processing overshoots, sleep is 0
      (no negative sleep accumulation).
    - Frame skip: if we're already past the next deadline when we finish
      processing, we read (and discard) buffered camera frames until the buffer
      is current, then display the next one.
    - Metric throttle: live metric widgets only updated every METRIC_UPDATE_EVERY
      frames.
    - Async audit log: entries buffered in memory, flushed every AUDIT_FLUSH_EVERY
      frames.
    """
    model = get_detector()
    recogniser = get_whitelist()

    col1, col2 = st.columns([3, 1])
    with col1:
        feed_placeholder = st.empty()
        stats_placeholder = st.empty()
    with col2:
        st.markdown(
            '<div class="section-header">LIVE METRICS</div>',
            unsafe_allow_html=True,
        )
        m1 = st.empty()
        m2 = st.empty()
        m3 = st.empty()

    stop_col, _ = st.columns([1, 4])
    with stop_col:
        if st.button("STOP"):
            st.session_state.running = False

    st.session_state.running = True

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot open webcam. Check device access.")
        return

    # Audit log buffer — flushed every AUDIT_FLUSH_EVERY frames
    audit_buffer: list = []

    try:
        next_deadline = time.time() + FRAME_INTERVAL

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            processed, results = process_frame(
                frame, model, recogniser,
                conf_threshold, whitelist_enabled, show_indicators, 
                whitelist_tolerance
            )
            update_stats(results)

            # Buffer audit entries (no disk I/O in hot loop)
            frame_n = st.session_state.frame_count
            for idx, r in enumerate(results):
                audit_buffer.append((frame_n, idx, r["bbox"], r["confidence"],
                                     r["tier"], r["is_whitelisted"]))

            # Flush audit buffer every N frames
            if frame_n % AUDIT_FLUSH_EVERY == 0 and audit_buffer:
                for entry in audit_buffer:
                    log_redaction(*entry)
                audit_buffer.clear()

            # Render frame
            rgb = bgr_to_rgb(processed)
            feed_placeholder.image(rgb, channels="RGB", use_container_width=True)
            stats_placeholder.markdown(render_stats_bar(results), unsafe_allow_html=True)

            # Throttle metric widget updates to reduce DOM patches
            if frame_n % METRIC_UPDATE_EVERY == 0:
                tc = st.session_state.tier_counts
                m1.metric("Total Redactions", st.session_state.total_redactions)
                m2.metric("Frames Processed", st.session_state.frame_count)
                m3.metric("T3 Pixelations", tc.get(3, 0))

            # Deadline sleep — never accumulates lag
            now = time.time()
            if now < next_deadline:
                time.sleep(next_deadline - now)
            # Skip stale buffered camera frames if we overshot deadline
            elif now > next_deadline + FRAME_INTERVAL:
                frames_behind = int((now - next_deadline) / FRAME_INTERVAL)
                for _ in range(min(frames_behind, 3)):
                    cap.grab()  # discard stale frame from buffer (fast, no decode)

            next_deadline += FRAME_INTERVAL

    finally:
        # Flush remaining audit buffer on exit
        for entry in audit_buffer:
            log_redaction(*entry)
        cap.release()
        st.session_state.running = False


# ── Video file processing ──────────────────────────────────────────────────
def video_file_loop(conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance):
    """Process an uploaded video file and display the redacted output."""
    model = get_detector()
    recogniser = get_whitelist()

    uploaded = st.file_uploader(
        "Upload video file",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
    )

    if not uploaded:
        st.markdown(
            '<p style="font-family:IBM Plex Mono;font-size:11px;color:#888;">'
            'No file selected. Upload an mp4, avi, mov, or mkv file.</p>',
            unsafe_allow_html=True,
        )
        return

    # Write to temp file so OpenCV can open it
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    feed_placeholder = st.empty()
    stats_placeholder = st.empty()
    progress_bar = st.progress(0)

    stop_col, _ = st.columns([1, 4])
    with stop_col:
        if st.button("STOP"):
            st.session_state.running = False

    st.session_state.running = True
    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    audit_buffer: list = []

    try:
        processed_count = 0
        next_deadline = time.time() + FRAME_INTERVAL

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            processed, results = process_frame(
                frame, model, recogniser,
                conf_threshold, whitelist_enabled, show_indicators,
                whitelist_tolerance
            )
            update_stats(results)

            frame_n = st.session_state.frame_count
            for idx, r in enumerate(results):
                audit_buffer.append((frame_n, idx, r["bbox"], r["confidence"],
                                     r["tier"], r["is_whitelisted"]))

            if frame_n % AUDIT_FLUSH_EVERY == 0 and audit_buffer:
                for entry in audit_buffer:
                    log_redaction(*entry)
                audit_buffer.clear()

            rgb = bgr_to_rgb(processed)
            feed_placeholder.image(rgb, channels="RGB", use_container_width=True)
            stats_placeholder.markdown(render_stats_bar(results), unsafe_allow_html=True)

            processed_count += 1
            if total_frames > 0:
                progress_bar.progress(min(processed_count / total_frames, 1.0))

            now = time.time()
            if now < next_deadline:
                time.sleep(next_deadline - now)
            next_deadline += FRAME_INTERVAL

    finally:
        for entry in audit_buffer:
            log_redaction(*entry)
        cap.release()
        os.unlink(tmp_path)
        st.session_state.running = False

    st.markdown(
        '<p style="font-family:IBM Plex Mono;font-size:11px;color:#42f575;">'
        f'COMPLETE — {processed_count} frames processed.</p>',
        unsafe_allow_html=True,
    )


# ── Main layout ────────────────────────────────────────────────────────────
def main():
    mode, conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance = build_sidebar()

    # App title
    st.markdown(
        '<div class="app-title">'
        '<div class="name">CONTEXTSHIELD</div>'
        '<div class="divider">─────────────────────────────────────────</div>'
        '<div class="sub">Real-time privacy redaction engine &nbsp; // &nbsp; v1.0</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Enrolment flow (takes over the main area temporarily)
    if st.session_state.enroll_mode:
        enrollment_flow()
        return

    # Model loading indicator
    with st.spinner("Loading YOLOv8 face detector…"):
        try:
            get_detector()
            detector_ok = True
        except Exception as exc:
            st.error(f"Could not load detector: {exc}")
            detector_ok = False

    if not detector_ok:
        st.stop()

    # Tier legend
    st.markdown(
        '<div style="display:flex;gap:8px;margin-bottom:16px;">'
        '<span class="tier-pill t0">T0 WHITELISTED</span>'
        '<span class="tier-pill t1">T1 SOFT BLUR</span>'
        '<span class="tier-pill t2">T2 STRONG BLUR</span>'
        '<span class="tier-pill t3">T3 PIXELATION</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    if mode == "Live Webcam":
        st.markdown('<div class="section-header">WEBCAM FEED</div>', unsafe_allow_html=True)
        if not st.session_state.running:
            if st.button("START WEBCAM"):
                webcam_loop(conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance)
        else:
            webcam_loop(conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance)

    else:
        st.markdown('<div class="section-header">VIDEO FILE</div>', unsafe_allow_html=True)
        video_file_loop(conf_threshold, show_indicators, whitelist_enabled, whitelist_tolerance)


if __name__ == "__main__":
    main()
