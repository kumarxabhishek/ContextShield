"""
core/detector.py — ContextShield face detection wrapper.

Wraps YOLOv8 face detection so the rest of the pipeline receives a
consistent, framework-agnostic list of bounding-box dicts regardless of
which model weights are loaded.

Model priority
--------------
1. yolov8n-face.pt  — dedicated face-detection weights (preferred).
2. yolov8n.pt       — general object-detection weights filtered to class 0
                      (person). Less accurate for faces but avoids a separate
                      download in constrained environments.

The model is intended to be loaded once and cached with
``@st.cache_resource`` in app.py to avoid reloading on every Streamlit
interaction.

Performance notes
-----------------
- ``imgsz=320`` reduces inference input resolution from the default 640 px
  to 320 px, delivering ~4× speed-up with negligible accuracy loss for
  near-field face detection.
- ``half=False`` is set explicitly to avoid auto-FP16 on GPU configs that
  can cause intermittent stutter on some driver versions.
- Device is selected automatically: CUDA if available, else CPU.
"""

import os
from typing import List, Dict

import numpy as np

# Lazy import — ultralytics is only imported when the detector is first used,
# so other modules can be imported even if ultralytics is not installed.
_ultralytics_imported = False
YOLO = None

# Auto-select inference device once at import time
_DEVICE: str = "cpu"
try:
    import torch
    _DEVICE = "0" if torch.cuda.is_available() else "cpu"
except ImportError:
    pass


def _import_ultralytics():
    global _ultralytics_imported, YOLO
    if not _ultralytics_imported:
        from ultralytics import YOLO as _YOLO  # type: ignore
        YOLO = _YOLO
        _ultralytics_imported = True


# Default model path — caller can override by passing model_path explicitly
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "yolov8n-face.pt"
)
FALLBACK_MODEL = "yolov8n.pt"

# Inference image size — 320 is ~4× faster than 640 with minimal accuracy drop
INFER_IMGSZ: int = 320


def load_detector(model_path: str = None):
    """
    Load and return a YOLOv8 model for face detection.

    Tries to load ``model_path`` first; if the file does not exist, falls back
    to ``yolov8n-face.pt`` (downloaded automatically by ultralytics on first
    use) and then to the general ``yolov8n.pt`` weights.

    Parameters
    ----------
    model_path : Explicit path to a .pt weights file, or None to use defaults.

    Returns
    -------
    A loaded ``ultralytics.YOLO`` model instance.
    """
    _import_ultralytics()

    candidates = []
    if model_path:
        candidates.append(model_path)
    candidates.append(DEFAULT_MODEL_PATH)
    # ultralytics will auto-download these if not present
    candidates.append("yolov8n-face.pt")
    candidates.append(FALLBACK_MODEL)

    last_error = None
    for path in candidates:
        try:
            model = YOLO(path)
            return model
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue

    raise RuntimeError(
        f"Could not load any YOLOv8 model. Tried: {candidates}. "
        f"Last error: {last_error}"
    )


def detect_faces(
    model,
    frame: np.ndarray,
    conf_threshold: float = 0.35,
) -> List[Dict]:
    """
    Run the YOLOv8 model on a single BGR frame and return detected faces.

    Parameters
    ----------
    model          : A loaded ``ultralytics.YOLO`` model returned by
                     ``load_detector()``.
    frame          : BGR numpy array (height × width × 3).
    conf_threshold : Minimum confidence to include a detection. Lower values
                     increase recall at the cost of more false positives.

    Returns
    -------
    List of dicts, one per detected face::

        [
            {"bbox": [x1, y1, x2, y2], "confidence": 0.87},
            ...
        ]

    Returns an empty list if no faces are detected or if an error occurs.

    Performance
    -----------
    - ``imgsz=INFER_IMGSZ`` (320 px) gives ~4× speed-up vs default 640 px.
    - ``half=False`` prevents FP16 auto-cast stutter on mixed GPU configs.
    - ``device`` is set to CUDA if available, else CPU.
    """
    if frame is None or frame.size == 0:
        return []

    try:
        results = model(
            frame,
            conf=conf_threshold,
            imgsz=INFER_IMGSZ,
            half=False,
            device=_DEVICE,
            verbose=False,
        )
    except Exception:  # noqa: BLE001
        return []

    faces: List[Dict] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            # If using general yolov8n.pt, filter to class 0 (person)
            cls = int(box.cls[0]) if box.cls is not None else 0
            # yolov8n-face only has one class (face=0); yolov8n class 0 = person
            # Accept class 0 from either model.
            if cls != 0:
                continue

            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            faces.append({"bbox": [x1, y1, x2, y2], "confidence": conf})

    return faces
