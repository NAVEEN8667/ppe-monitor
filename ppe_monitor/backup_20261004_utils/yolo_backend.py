"""
yolo_backend.py
----------------
YOLOv11 Inference Backend for the PPE Monitor.

This module implements the `InferenceBackend` protocol defined in detector.py.
It loads a trained YOLOv11 model and maps detected bounding-box classes to
the standard PPE dict format expected by the rest of the pipeline.

Worker Grouping Strategy:
    YOLOv11 detects individual PPE items as separate bounding boxes. This
    backend groups them into per-worker records using a spatial proximity
    algorithm: each PPE item is assigned to the nearest detected `person`
    bounding box. If no `person` class is present in the model, items are
    grouped by vertical position (column-based clustering).

Drop-in Replacement:
    In app.py → create_app(), change ONE line:

        # Before:
        app.detector = PPEDetector()

        # After:
        from utils.yolo_backend import YOLOv11Backend
        app.detector = PPEDetector(backend=YOLOv11Backend("runs/detect/ppe_training/weights/best.pt"))
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Class Name Mapping
# ---------------------------------------------------------------------------

# Maps the class names in your trained model to the standard PPE keys.
# Covers both the real CHVG dataset classes AND common alias names.
# If your model uses different names, update the LEFT side only.
CLASS_TO_PPE_KEY: Dict[str, str] = {
    # ── Helmet (any colour hard hat = wearing helmet)
    "helmet":      "helmet",
    "hard-hat":    "helmet",
    "hardhat":     "helmet",
    "blue":        "helmet",   # CHVG dataset: blue hard hat
    "red":         "helmet",   # CHVG dataset: red hard hat
    "white":       "helmet",   # CHVG dataset: white hard hat
    "yellow":      "helmet",   # CHVG dataset: yellow hard hat
    # ── No-helmet (bare head = violation, maps to helmet=False)
    "no-helmet":   "no_helmet",
    "head":        "no_helmet", # CHVG dataset: bare head without helmet
    # ── Vest
    "safety-vest": "vest",
    "vest":        "vest",
    "hi-vis":      "vest",
    # ── Gloves
    "gloves":      "gloves",
    "glove":       "gloves",
    # ── Goggles
    "goggles":     "goggles",
    "glass":       "goggles",   # CHVG dataset class name
    "safety-glasses": "goggles",
    "glasses":     "goggles",
}

# Class names that indicate a detected person / worker
PERSON_CLASS_NAMES = {"person", "worker", "human"}

# Class name that marks a NO-HELMET violation (bare head)
NO_HELMET_KEY = "no_helmet"

# Confidence threshold — detections below this are ignored
DEFAULT_CONFIDENCE: float = 0.30

# IoU threshold for NMS
DEFAULT_IOU: float = 0.45

# Maximum horizontal distance (as fraction of image width) to associate
# a PPE item with a person bounding box
MAX_ASSOCIATION_DIST: float = 0.3


# ---------------------------------------------------------------------------
# Bounding Box Helpers
# ---------------------------------------------------------------------------

def _box_centre(box_xyxy: List[float]) -> Tuple[float, float]:
    """Return the (cx, cy) centre of a xyxy bounding box."""
    x1, y1, x2, y2 = box_xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Return Euclidean distance between two (x, y) points."""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


# ---------------------------------------------------------------------------
# Worker Grouping
# ---------------------------------------------------------------------------

def _group_by_person(
    person_boxes: List[Dict[str, Any]],
    ppe_detections: List[Dict[str, Any]],
    img_width: float,
) -> List[Dict[str, Any]]:
    """
    Associate each detected PPE item with the nearest person bounding box.

    Args:
        person_boxes:    List of person detection dicts with 'box' key (xyxy).
        ppe_detections:  List of PPE detection dicts with 'box' and 'ppe_key'.
        img_width:       Image width in pixels (for distance normalisation).

    Returns:
        List of per-worker dicts in the standard format.
    """
    workers: List[Dict[str, Any]] = []

    for idx, person in enumerate(person_boxes, start=1):
        person_cx, person_cy = _box_centre(person["box"])
        worker: Dict[str, Any] = {
            "id":     idx,
            "helmet":  False,
            "vest":    False,
            "gloves":  False,
            "goggles": False,
        }

        max_dist = img_width * MAX_ASSOCIATION_DIST

        for ppe in ppe_detections:
            ppe_cx, ppe_cy = _box_centre(ppe["box"])
            dist = _euclidean((person_cx, person_cy), (ppe_cx, ppe_cy))
            if dist <= max_dist:
                key = ppe["ppe_key"]
                if key == NO_HELMET_KEY:
                    # Bare head detected — only set helmet=False if not
                    # already confirmed True by a real helmet detection
                    if not worker["helmet"]:
                        worker["helmet"] = False
                elif key in worker:
                    worker[key] = True

        workers.append(worker)

    return workers


def _group_by_columns(
    ppe_detections: List[Dict[str, Any]],
    img_width: float,
    img_height: float,
) -> List[Dict[str, Any]]:
    """
    Fallback grouping when no person boxes are detected.

    Divides the image into vertical columns and assigns all PPE detections
    in each column to one worker. The number of columns is determined by the
    horizontal spread of detections.

    Args:
        ppe_detections: List of PPE detection dicts.
        img_width:      Image width in pixels.
        img_height:     Image height in pixels.

    Returns:
        List of per-worker dicts.
    """
    if not ppe_detections:
        return []

    # Cluster by x-centre using a simple sweep
    sorted_ppe = sorted(ppe_detections, key=lambda d: _box_centre(d["box"])[0])
    col_width  = img_width * MAX_ASSOCIATION_DIST

    workers: List[Dict[str, Any]] = []
    current_worker: Optional[Dict[str, Any]] = None
    current_right_edge: float = -1.0

    for ppe in sorted_ppe:
        cx, _cy = _box_centre(ppe["box"])
        if current_worker is None or cx > current_right_edge:
            current_worker = {
                "id":     len(workers) + 1,
                "helmet":  False,
                "vest":    False,
                "gloves":  False,
                "goggles": False,
            }
            workers.append(current_worker)
            current_right_edge = cx + col_width

        key = ppe["ppe_key"]
        if key in current_worker:
            current_worker[key] = True

    return workers


# ---------------------------------------------------------------------------
# YOLOv11 Backend Class
# ---------------------------------------------------------------------------

class YOLOv11Backend:
    """
    YOLOv11 inference backend that satisfies the InferenceBackend protocol.

    Loads a trained `best.pt` model and converts raw bounding-box detections
    into the standard per-worker PPE dict format used by the compliance pipeline.

    Args:
        model_path:  Path to your trained best.pt weights file.
        confidence:  Minimum confidence threshold for detections (0.0–1.0).
        iou:         NMS IoU threshold (0.0–1.0).

    Example:
        from utils.yolo_backend import YOLOv11Backend
        from utils.detector import PPEDetector

        detector = PPEDetector(backend=YOLOv11Backend("runs/detect/ppe_training/weights/best.pt"))
        results  = detector.detect("site_photo.jpg")
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
    ) -> None:
        """
        Initialise the backend by loading the YOLO model.

        Args:
            model_path: Path to the trained .pt weights file.
            confidence: Detection confidence threshold.
            iou:        Non-maximum suppression IoU threshold.

        Raises:
            FileNotFoundError: If model_path does not exist.
            ImportError:       If ultralytics is not installed.
        """
        model_path = str(Path(model_path).resolve())

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YOLOv11 model not found: {model_path}\n"
                "Run `python train/train.py` first to generate best.pt."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics package is required for YOLOv11 inference.\n"
                "Install it with:  pip install ultralytics"
            ) from exc

        log.info("Loading YOLOv11 model from: %s", model_path)
        self._model      = YOLO(model_path)
        self._confidence = confidence
        self._iou        = iou
        self._class_names: Dict[int, str] = self._model.names  # {0: 'helmet', ...}

        log.info(
            "Model loaded. Classes: %s | Confidence: %.2f | IoU: %.2f",
            list(self._class_names.values()),
            self._confidence,
            self._iou,
        )

    # ---------------------------------------------------------------- public

    def predict(self, image_path: str, save_annotated_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Run YOLOv11 inference on an image and return per-worker PPE dicts.

        Args:
            image_path: Absolute or relative path to the image file.
            save_annotated_path: Optional path to save annotated detection image.

        Returns:
            List of worker dicts in the standard format:
            [{"id": 1, "helmet": True, "vest": False, "gloves": True, "goggles": False}, ...]

        Raises:
            FileNotFoundError: If the image file does not exist.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        log.debug("Running inference on: %s", image_path)

        results = self._model(
            image_path,
            conf    = self._confidence,
            iou     = self._iou,
            verbose = False,
        )

        if not results:
            log.warning("No detections returned for: %s", image_path)
            return []

        result      = results[0]

        if save_annotated_path:
            try:
                import cv2
                annotated_img = result.plot()
                cv2.imwrite(save_annotated_path, annotated_img)
                log.info("Saved annotated image to: %s", save_annotated_path)
            except Exception as exc:
                log.warning("Failed to save annotated image: %s", exc)

        img_width   = float(result.orig_shape[1])
        img_height  = float(result.orig_shape[0])

        person_boxes: List[Dict[str, Any]] = []
        ppe_items:    List[Dict[str, Any]] = []

        # Parse bounding boxes
        for box in result.boxes:
            cls_idx   = int(box.cls.item())
            cls_name  = self._class_names.get(cls_idx, "unknown").lower()
            conf      = float(box.conf.item())
            xyxy      = box.xyxy[0].tolist()          # [x1, y1, x2, y2]

            if cls_name in PERSON_CLASS_NAMES:
                person_boxes.append({"box": xyxy, "conf": conf})
                continue

            ppe_key = CLASS_TO_PPE_KEY.get(cls_name)
            if ppe_key:
                ppe_items.append({"box": xyxy, "conf": conf, "ppe_key": ppe_key})
            else:
                log.debug("Unknown class '%s' (idx %d) — skipping.", cls_name, cls_idx)

        log.debug(
            "Parsed %d person(s) and %d PPE item(s) from detections.",
            len(person_boxes), len(ppe_items),
        )

        # Group PPE items into per-worker records
        if person_boxes:
            from utils.hungarian_assoc import associate_hungarian
            # Read settings from CFG to match video pipeline
            from config_loader import CFG
            assoc_thr = float(CFG.get("association_threshold", 0.25))
            pad_top   = float(CFG.get("person_pad_top", 0.10))
            min_h     = int(CFG.get("min_person_height", 40))
            
            workers = associate_hungarian(
                person_boxes, ppe_items,
                min_score=assoc_thr, pad_top=pad_top, min_height=min_h,
            )
        else:
            log.info(
                "No person/worker class detected — using column-grouping fallback."
            )
            workers = _group_by_columns(ppe_items, img_width, img_height)

        if not workers:
            log.warning(
                "Could not build any worker records from detections. "
                "Check that your model detects 'person' or PPE classes correctly."
            )
            return []

        log.info("Detected %d worker(s) in %s", len(workers), os.path.basename(image_path))
        return workers

    # --------------------------------------------------------------- helpers

    @property
    def model_classes(self) -> Dict[int, str]:
        """Return the class index → name mapping from the loaded model."""
        return dict(self._class_names)
