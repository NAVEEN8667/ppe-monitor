"""
video_pipeline.py
-----------------
Background inference thread that runs the entire real-time pipeline:

    VideoSource → YOLO track() → Hungarian association →
    ComplianceTracker → SQLite → Telegram → MJPEG frame buffer

Phase 1 + 2 + 3 integration.

Usage (from Flask app):
    pipeline = VideoPipeline(cfg=CFG, repo=repo, notifier=notifier)
    session_id = pipeline.start(source="data/videos/site.mp4", name="Demo")
    # ...
    pipeline.stop()
    annotated_jpeg = pipeline.latest_frame()
    events = pipeline.drain_events()
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config_loader import CFG
from db.repository import Repository
from utils.compliance_tracker import ComplianceTracker, ViolationEvent
from utils.notifier import Notifier
from utils.video_source import VideoSource

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PPE item display colours  (BGR for OpenCV)
# ---------------------------------------------------------------------------
_COLOUR_OK      = (34, 197, 94)   # green
_COLOUR_VIOL    = (60, 60, 239)   # red-ish
_COLOUR_UNKNOWN = (150, 150, 150) # grey
_COLOUR_PERSON  = (255, 165, 0)   # orange
_REQUIRED_PPE   = CFG.get("required_ppe", ["helmet", "vest", "goggles"])
_PPE_DISPLAY    = {"helmet": "Helmet", "vest": "Vest", "goggles": "Goggles", "gloves": "Gloves"}


class VideoPipeline:
    """
    Thread-safe video processing pipeline.

    Args:
        repo:     Repository instance (SQLite).
        notifier: Notifier instance (Telegram).
    """

    def __init__(self, repo: Repository, notifier: Notifier) -> None:
        self._repo      = repo
        self._notifier  = notifier

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Latest JPEG frame for MJPEG endpoint
        self._frame_lock = threading.Lock()
        self._snapshot_frame_lock = threading.Lock()
        self._snapshot_frame: Optional[np.ndarray] = None
        
        # Initialize with a black frame to prevent browser TTFB stall
        black = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(black, "Initializing Pipeline...", (150, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        _, buf = cv2.imencode(".jpg", black, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self._latest_frame: Optional[bytes] = buf.tobytes()

        # SSE event queue (dicts)
        self._event_lock  = threading.Lock()
        self._event_queue: List[Dict[str, Any]] = []

        # Current session state
        self._session_id:   Optional[str] = None
        self._session_name: str = ""
        self._source_str:   str = ""
        self._running = False

    # ---------------------------------------------------------------- public

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    def start(self, source: str, name: str) -> str:
        """
        Start the pipeline for a given source.

        Args:
            source: File path, "0" for webcam, or RTSP URL.
            name:   Human-readable session name.

        Returns:
            The new session UUID.
        """
        if self._running:
            raise RuntimeError("Pipeline already running. Stop it first.")

        self._stop_event.clear()
        self._cleanup_old_snapshots()
        self._source_str   = source
        self._session_name = name
        self._session_id   = self._repo.create_session(
            name=name, source=source, started_at=time.time()
        )

        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="VideoPipeline",
        )
        self._running = True
        self._thread.start()
        log.info("Pipeline started: session %s source=%s", self._session_id[:8], source)
        return self._session_id

    def stop(self) -> None:
        """Signal the pipeline to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self._running = False
        if self._session_id:
            self._repo.end_session(self._session_id, time.time())
        log.info("Pipeline stopped.")

    def latest_frame(self) -> Optional[bytes]:
        """Return the latest JPEG-encoded annotated frame (thread-safe)."""
        with self._frame_lock:
            return self._latest_frame

    def drain_events(self) -> List[Dict[str, Any]]:
        """Return and clear pending SSE events (thread-safe)."""
        with self._event_lock:
            events = list(self._event_queue)
            self._event_queue.clear()
        return events

    def status(self) -> Dict[str, Any]:
        return {
            "running":    self._running,
            "session_id": self._session_id,
            "name":       self._session_name,
            "source":     self._source_str,
        }

    # ---------------------------------------------------------------- private

    def _run(self) -> None:
        """Main inference loop running in a background thread."""
        try:
            self._inference_loop()
        except Exception:
            log.exception("Pipeline crashed — stopping session")
        finally:
            self._running = False

    def _inference_loop(self) -> None:
        from ultralytics import YOLO

        model_path = CFG.get("model_path", "")
        if not model_path or not os.path.exists(model_path):
            # Auto-detect
            project_root = os.path.dirname(os.path.dirname(__file__))
            candidates = [
                os.path.join(project_root, "runs", "detect", "ppe_training", "weights", "best.pt"),
                os.path.join(project_root, "yolo11s.pt"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    model_path = c
                    break

        if not model_path or not os.path.exists(model_path):
            log.error("No model weights found. Pipeline cannot start.")
            self._push_event("error", {"message": "No model found. Set YOLO_MODEL_PATH."})
            return

        print("DEBUG: PIPELINE THREAD: Loading model", model_path, flush=True)
        log.info("Loading model: %s", model_path)
        model = YOLO(model_path)
        print("DEBUG: PIPELINE THREAD: Model loaded successfully", flush=True)

        tracker_cfg = CFG.get("tracker_config", "bytetrack.yaml")
        target_fps  = float(CFG.get("target_fps", 15))
        import torch
        device_cfg = CFG.get("device", "")
        if device_cfg:
            device = device_cfg
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        conf        = float(CFG.get("confidence", 0.30))
        iou_val     = float(CFG.get("iou", 0.45))
        imgsz       = int(CFG.get("imgsz", 640))
        quality     = int(CFG.get("stream_quality", 80))
        onset       = float(CFG.get("onset_seconds", 2.0))
        clear_s     = float(CFG.get("clear_seconds", 1.5))
        assoc_mode  = CFG.get("association_mode", "hungarian")
        assoc_thr   = float(CFG.get("association_threshold", 0.25))
        pad_top     = float(CFG.get("person_pad_top", 0.10))
        min_h       = int(CFG.get("min_person_height", 40))

        # Violation → db ID mapping for closing events
        open_violation_ids: Dict[Tuple[int, str], int] = {}

        def on_open(evt: ViolationEvent) -> None:
            snap = self._save_snapshot(evt.track_id, evt.item, evt.timestamp)
            vid = self._repo.open_violation(
                session_id=self._session_id,
                track_id=evt.track_id,
                item=evt.item,
                start_ts=evt.timestamp,
                snapshot_path=snap,
            )
            open_violation_ids[(evt.track_id, evt.item)] = vid
            self._push_event("violation_open", {
                "track_id":  evt.track_id,
                "item":      evt.item,
                "timestamp": evt.timestamp,
                "snapshot":  os.path.basename(snap) if snap else None,
                "vid":       vid,
            })
            self._notifier.send(
                track_id=evt.track_id,
                item=evt.item,
                session_name=self._session_name,
                snapshot_path=snap,
            )

        def on_close(evt: ViolationEvent) -> None:
            vid = open_violation_ids.pop((evt.track_id, evt.item), None)
            if vid is not None:
                self._repo.close_violation(vid, evt.timestamp)
            self._push_event("violation_close", {
                "track_id":  evt.track_id,
                "item":      evt.item,
                "timestamp": evt.timestamp,
            })

        tracker = ComplianceTracker(
            onset_seconds=onset,
            clear_seconds=clear_s,
            on_open=on_open,
            on_close=on_close,
        )

        # Compliance timing must use the same source-time base as the frames.
        # VideoSource supplies video timestamps for files and monotonic elapsed
        # timestamps for live inputs, so both paths remain internally consistent.
        prev_ts: Optional[float] = None

        print("DEBUG: PIPELINE THREAD: Opening video source", self._source_str, flush=True)
        with VideoSource(self._source_str, target_fps=target_fps, imgsz=imgsz) as vs:
            for frame, vid_ts in vs:
                if self._stop_event.is_set():
                    break
                print("DEBUG: PIPELINE THREAD: Processing frame at", vid_ts, flush=True)

                dt = 0.0 if prev_ts is None else max(0.0, float(vid_ts - prev_ts))
                prev_ts = float(vid_ts)
                with self._snapshot_frame_lock:
                    self._snapshot_frame = frame.copy()

                # ── YOLO tracking ─────────────────────────────────────────
                try:
                    results = model.track(
                        frame,
                        conf=conf,
                        iou=iou_val,
                        device=device,
                        tracker=tracker_cfg,
                        persist=True,
                        verbose=False,
                    )
                except Exception as exc:
                    log.warning("Inference error: %s", exc)
                    continue

                if not results or results[0].boxes is None:
                    self._set_frame(frame, quality)
                    continue

                result = results[0]
                class_names: Dict[int, str] = model.names

                # ── Parse boxes ───────────────────────────────────────────
                person_boxes: List[Dict] = []
                ppe_items:    List[Dict] = []
                track_ids_seen = set()

                from utils.yolo_backend import CLASS_TO_PPE_KEY, PERSON_CLASS_NAMES, NO_HELMET_KEY

                for box in result.boxes:
                    cls_idx  = int(box.cls.item())
                    cls_name = class_names.get(cls_idx, "unknown").lower()
                    conf_val = float(box.conf.item())
                    xyxy     = box.xyxy[0].tolist()
                    tid      = int(box.id.item()) if box.id is not None else -1

                    if cls_name in PERSON_CLASS_NAMES:
                        person_boxes.append({"box": xyxy, "conf": conf_val, "track_id": tid})
                        if tid >= 0:
                            track_ids_seen.add(tid)
                    else:
                        ppe_key = CLASS_TO_PPE_KEY.get(cls_name)
                        if ppe_key:
                            ppe_items.append({"box": xyxy, "conf": conf_val, "ppe_key": ppe_key})

                # ── Associate PPE → persons ───────────────────────────────
                if assoc_mode == "hungarian":
                    from utils.hungarian_assoc import associate_hungarian
                    workers = associate_hungarian(
                        person_boxes, ppe_items,
                        min_score=assoc_thr, pad_top=pad_top, min_height=min_h,
                    )
                else:
                    from utils.yolo_backend import _group_by_person, _group_by_columns
                    img_w = float(frame.shape[1])
                    img_h = float(frame.shape[0])
                    if person_boxes:
                        raw = _group_by_person(person_boxes, ppe_items, img_w)
                    else:
                        raw = _group_by_columns(ppe_items, img_w, img_h)
                    # Wrap raw dicts to include track_id and occluded fields
                    workers = []
                    for idx, r in enumerate(raw):
                        tid = person_boxes[idx]["track_id"] if idx < len(person_boxes) else -1
                        workers.append({**r, "track_id": tid, "occluded": False, "box": person_boxes[idx]["box"] if idx < len(person_boxes) else [0,0,0,0]})

                # ── Update compliance tracker ─────────────────────────────
                for wi, w in enumerate(workers):
                    tid = w.get("track_id", -1)
                    if tid < 0:
                        continue
                    occluded = w.get("occluded", False)

                    for item in _REQUIRED_PPE:
                        val = w.get(item)
                        if occluded or val is None:
                            status = "unknown"
                        elif val:
                            status = "ok"
                        else:
                            status = "violation"
                        tracker.update(tid, item, status, vid_ts, dt)

                # ── Annotate frame ────────────────────────────────────────
                annotated = self._annotate(frame, workers, tracker)
                self._set_frame(annotated, quality)

        log.info("Video source exhausted or stop requested.")

    def _annotate(
        self,
        frame: np.ndarray,
        workers: List[Dict],
        tracker: "ComplianceTracker",
    ) -> np.ndarray:
        """Draw bounding boxes and PPE status on the frame."""
        out = frame.copy()
        for w in workers:
            box = w.get("box")
            if not box:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            tid = w.get("track_id", -1)
            occluded = w.get("occluded", False)

            # Determine overall status colour
            any_viol = any(
                tracker.is_violating(tid, item)
                for item in _REQUIRED_PPE
            ) if tid >= 0 else False

            box_colour = _COLOUR_VIOL if any_viol else _COLOUR_OK
            if occluded:
                box_colour = _COLOUR_UNKNOWN

            cv2.rectangle(out, (x1, y1), (x2, y2), box_colour, 2)

            # Label
            label = f"W{tid}" if tid >= 0 else "W?"
            cv2.putText(out, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_colour, 2)

            # Per-item pills
            for i, item in enumerate(_REQUIRED_PPE):
                val = w.get(item)
                is_viol = tracker.is_violating(tid, item) if tid >= 0 else False
                colour = _COLOUR_VIOL if is_viol else (_COLOUR_OK if val else _COLOUR_UNKNOWN)
                text = f"{_PPE_DISPLAY.get(item, item)[:3]}:{'OK' if val else ('?' if val is None else 'NO')}"
                cv2.putText(out, text, (x1, y2 + 15 + i * 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)

        # Overlay: active violation count
        active = len(tracker.active_violations())
        cv2.putText(out, f"Active violations: {active}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if active else (0, 200, 0), 2)
        return out

    def _set_frame(self, frame: np.ndarray, quality: int) -> None:
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        with self._frame_lock:
            self._latest_frame = buf.tobytes()

    def _push_event(self, event_type: str, data: Dict[str, Any]) -> None:
        with self._event_lock:
            self._event_queue.append({"type": event_type, "data": data})

    def _save_snapshot(self, track_id: int, item: str, ts: float) -> Optional[str]:
        """Save the frame that opened the violation, rather than the previous display frame."""
        snap_dir = CFG.get("snapshots_dir", "data/snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        fname = f"snap_{int(ts)}_{track_id}_{item}.jpg"
        path  = os.path.join(snap_dir, fname)
        with self._snapshot_frame_lock:
            frame = None if self._snapshot_frame is None else self._snapshot_frame.copy()
        if frame is not None:
            ok, frame_bytes = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                with open(path, "wb") as fh:
                    fh.write(frame_bytes.tobytes())
                return path
            return None
        return None

    def _cleanup_old_snapshots(self) -> None:
        """Apply the configured snapshot retention window at session start."""
        retention_days = int(CFG.get("snapshot_retention_days", 30))
        if retention_days <= 0:
            return
        cutoff = time.time() - retention_days * 86400
        snap_dir = CFG.get("snapshots_dir", "data/snapshots")
        if not os.path.isdir(snap_dir):
            return
        for name in os.listdir(snap_dir):
            path = os.path.join(snap_dir, name)
            try:
                if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                    os.remove(path)
            except OSError:
                log.warning("Could not remove expired snapshot: %s", path)
