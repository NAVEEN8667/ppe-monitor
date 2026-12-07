"""
video_source.py
---------------
VideoSource abstraction: supports video files, webcam indices, and RTSP URLs.

Phase 1 — Video Pipeline
"""

from __future__ import annotations

import logging
import time
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoSource:
    """
    Unified iterator over video frames from a file, webcam, or RTSP stream.

    Args:
        source:     File path, webcam index (int or str digit), or RTSP URL.
        target_fps: Desired processing FPS.  Frames are skipped so that the
                    pipeline never runs faster than this rate.  Use 0 to
                    process every frame.
        imgsz:      Resize the shorter side to this value. 0 = no resize.

    Usage:
        with VideoSource("data/videos/site.mp4", target_fps=15) as vs:
            for frame, ts in vs:
                process(frame)
    """

    def __init__(
        self,
        source: str | int,
        target_fps: float = 15.0,
        imgsz: int = 640,
    ) -> None:
        # Normalise source: "0" → 0 (webcam)
        if isinstance(source, str) and source.strip().isdigit():
            source = int(source.strip())

        self._source    = source
        self._target_fps = max(0.0, target_fps)
        self._imgsz     = imgsz
        self._cap: Optional[cv2.VideoCapture] = None
        self._native_fps: float = 30.0

    # ---------------------------------------------------------------- context

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

    # ---------------------------------------------------------------- public

    def open(self) -> None:
        """Open the video capture device. Raises on failure."""
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise IOError(
                f"Cannot open video source: {self._source!r}. "
                "Check the path, webcam index, or RTSP URL."
            )
        self._native_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        log.info(
            "Opened source %r — native FPS: %.1f, target FPS: %.1f",
            self._source, self._native_fps, self._target_fps,
        )

    def release(self) -> None:
        """Release the capture device."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            log.info("VideoSource released: %r", self._source)

    @property
    def native_fps(self) -> float:
        return self._native_fps

    @property
    def frame_count(self) -> int:
        """Total frames in a video file; -1 for live streams."""
        if self._cap is None:
            return -1
        fc = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fc if fc > 0 else -1

    @property
    def is_file(self) -> bool:
        return isinstance(self._source, str) and not self._source.startswith("rtsp")

    def frames(self) -> Generator[Tuple[np.ndarray, float], None, None]:
        """
        Yield (frame, timestamp_seconds) at the target FPS.

        The generator handles frame-skipping internally so that the caller
        always receives frames at or below target_fps regardless of the
        source's native frame rate.

        For video files: uses deterministic video time (CAP_PROP_POS_MSEC).
        For live streams: uses wall-clock time (time.monotonic()).
        """
        if self._cap is None:
            raise RuntimeError("Call open() before iterating frames.")

        frame_interval = 1.0 / self._target_fps if self._target_fps > 0 else 0.0
        last_yield_time = 0.0

        # Detect if this is a live source (webcam or RTSP)
        is_live = isinstance(self._source, int) or \
                  (isinstance(self._source, str) and self._source.startswith("rtsp"))

        # For live sources, initialize wall-clock tracking
        start_wallclock = time.monotonic() if is_live else None

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break  # End of file or dropped stream

            # Timestamp assignment: video time for files, wall-clock for live
            if is_live:
                ts = time.monotonic() - start_wallclock
            else:
                ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            if frame_interval > 0 and (ts - last_yield_time) < frame_interval - 1e-3:
                continue  # Skip frame to hit target FPS
            last_yield_time = ts

            if self._imgsz > 0:
                frame = _resize_keep_aspect(frame, self._imgsz)

            yield frame, ts

    def __iter__(self):
        return self.frames()

    # ---------------------------------------------------------------- info

    def source_info(self) -> dict:
        """Return metadata about the source (for logging / UI)."""
        return {
            "source":     str(self._source),
            "native_fps": self._native_fps,
            "target_fps": self._target_fps,
            "frame_count": self.frame_count,
            "is_file":    self.is_file,
        }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _resize_keep_aspect(frame: np.ndarray, max_side: int) -> np.ndarray:
    """Resize so the longer side equals max_side, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
