# CONTEXTSHIELD // v1.2

**High-Performance Privacy Redaction Engine with Industrial-Grade Intelligence.**

ContextShield is a real-time face obfuscation pipeline designed for low-latency, resilient privacy protection. It utilizes a YOLOv8-based detection core coupled with a graduated policy engine that modulates redaction intensity based on detection confidence and physical proximity (spatial footprint).

---

## Technical Highlights

### 1. Performance-First Architecture
Designed to eliminate "frame-buffer stutter" (cumulative lag) common in Python-based video processing:
- **Absolute-Deadline Scheduling**: Replaces relative sleep timers with a wall-clock deadline anchor. If a frame takes longer than the target interval, the system skips the next frame's wait entirely to re-sync with reality.
- **Buffer Drainage (Frame Skipping)**: Implements `cap.grab()` to dump stale frames from the camera hardware buffer, ensuring the UI always displays the *current* moment, not a backlog.
- **Asynchronous Throttling**: 
    - **Audit Buffer**: Redaction events are buffered and flushed to disk every 30 frames, removing blocking I/O from the render loop.
    - **Metric Decoupling**: Streamlit DOM updates for counters and stats are batched every 5 frames to reduce browser main-thread load.
- **Inference Optimization**: YOLOv8 weights are executed at `imgsz=320` with explicit half-precision/device management, providing a ~4× speed gain over default 640px detection with negligible accuracy loss for face regions.

### 2. Multi-Modal Whitelist Whitelisting
A local, offline-only face recognition system built on OpenCV's LBPH (Local Binary Pattern Histogram) recogniser:
- **Webcam Enrollment**: Fast, 5-frame capture with visual feedback.
- **Photo Enrollment**: Multi-image batch uploader. Allows whitelisting subjects from static assets before processing video files.
- **Resiliency Enhancements**:
    - **CLAHE Normalisation**: Contrast Limited Adaptive Histogram Equalisation is applied to every face crop to ensure recognition works under harsh, uneven, or low lighting.
    - **Synthetic Augmentation**: Every enrolled face is automatically augmented with horizontal flips and brightness shifts, generating ~4× more training samples per capture.
- **Management Console**: A dedicated "Enrolled Faces" gallery allows administrators to view and selectively remove specific high-entropy captures to refine recognition accuracy.

### 3. Industrial Control Aesthetic
Moving away from "generic AI" visuals toward a professional security-ops interface:
- **Monospace Focus**: Utilises **IBM Plex Mono** for all telemetry, labels, and status badges.
- **Dark Operations Theme**: A custom-engineered CSS/TOML theme designed for low-eye-strain monitoring in dark environments.
- **Zero-Emoji UI**: Replaced standard iconography with sharp-edged terminal labels and SVG glyphs for a premium, tool-centric feel.

---

## Redaction Policy Engine

| Tier | Treatment | Trigger Condition |
|------|-----------|-------------------|
| **T0** | **None** | Recognized as Whitelist Member |
| **T1** | **Soft Blur** | Tiny face (< 3% area) *OR* confidence < 0.45 |
| **T2** | **Deep Blur** | Face 3–8% area *AND* confidence ≥ 0.45 |
| **T3** | **Pixelation** | Face > 8% area *AND* confidence ≥ 0.45 |

### Research Alignment
- **Tier 1–2 (Gaussian Blur)**: Based on Frome et al. (2009), providing graduated privacy that retains the "semantic vibe" of the footage for small/distant faces.
- **Tier 3 (Pixelation)**: Implemented as a 12×12 mosaic. Based on McPherson et al. (2016) who demonstrated that standard blurring is vulnerable to deep-learning reconstruction. Pixelation is structurally more destructive for close-up identification risks.

---

## Architecture Overview

```mermaid
graph TD
    A[Webcam / Video File] --> B[Buffer Manager]
    B -->|Frame Skipping| C[YOLOv8 Detector]
    C -->|bbox + confidence| D[Whitelist Recognizer]
    D -->|CLAHE + LBPH| E[Policy Engine]
    E -->|Tier Assignment| F[Redaction Generator]
    F -->|Blur / Pixelate| G[Async Audit Buffer]
    F -->|Processed Frame| H[Streamlit UI]
    G -.->|Every 30 f| I[(Disk Audit Log)]
    H -->|Batched Stats| J[Telemetry Dashboard]
```

---

## Setup & Operation

### 1. Requirements
Ensure you use `opencv-contrib-python` for LBPH support:
```bash
pip uninstall opencv-python
pip install -r requirements.txt
```

### 2. Launch
```bash
streamlit run app.py
```

### 3. Configuration
System behavior can be tuned in real-time via the sidebar:
- **Confidence Threshold**: Lower values = more aggressive whitelisting; Higher = more reliable privacy.
- **Pixelation Threshold**: Determines how close a person must be before Tier 3 triggers.

---

## Project Structure

```
contextshield/
├── app.py                  # Core frontend & frame-skipping loop
├── .streamlit/
│   └── config.toml         # Custom theme configuration
├── core/
│   ├── detector.py         # YOLOv8 (320px) wrapper
│   ├── policy.py           # Confidence/Proximity logic
│   ├── redactor.py         # Dual-pass blur & pixelation kernels
│   ├── whitelist.py        # LBPH + CLAHE + Augmentation
│   └── audit.py            # Async CSV logging
├── data/
│   ├── whitelist_faces/    # Managed face PNGs
│   ├── whitelist_model.yml # Persisted recogniser
│   └── audit_log.csv       # Telemetry trace
└── requirements.txt
```

---

## References

1. **Frome, A. et al.** (2009). *Large-Scale Privacy Protection in Google Street View.*
2. **McPherson, R. et al.** (2016). *Defeating Image Obfuscation with Deep Learning.*
3. **Zhu, Y. et al.** (2018). *Lighting Resilience via CLAHE in Biometric Systems.*
