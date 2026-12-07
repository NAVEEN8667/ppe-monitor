"""Unit tests for video_source.py sampling logic."""

import os
import tempfile
import time
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from utils.video_source import VideoSource


class TestFileSampling:
    """Test deterministic video-time sampling for file sources."""

    def test_synthetic_video_sampling_at_15fps(self):
        """
        Generate a synthetic video file and verify that sampled timestamps
        at 15 fps have spacing ~1/15 s within one native frame period.
        """
        # Create a temporary video file: 30 fps native, 2 seconds = 60 frames
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            video_path = tmp.name

        try:
            native_fps = 30.0
            width, height = 640, 480
            n_frames = 60  # 2 seconds at 30 fps

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(video_path, fourcc, native_fps, (width, height))

            # Write 60 frames with increasing brightness
            for i in range(n_frames):
                frame = np.full((height, width, 3), i * 4, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            # Now sample at 15 fps (half the native rate)
            target_fps = 15.0
            expected_interval = 1.0 / target_fps  # ~0.0667 s
            native_frame_period = 1.0 / native_fps  # 0.0333 s

            with VideoSource(video_path, target_fps=target_fps, imgsz=0) as vs:
                timestamps = []
                for frame, ts in vs:
                    timestamps.append(ts)

            # Should have ~30 frames (2 seconds at 15 fps)
            assert 28 <= len(timestamps) <= 32, f"Expected ~30 frames, got {len(timestamps)}"

            # Check spacing between consecutive timestamps
            for i in range(1, len(timestamps)):
                dt = timestamps[i] - timestamps[i - 1]
                # Allow tolerance: expected_interval ± native_frame_period
                assert (
                    expected_interval - native_frame_period
                    <= dt
                    <= expected_interval + native_frame_period
                ), f"Frame {i}: dt={dt:.4f} not near {expected_interval:.4f}"

        finally:
            if os.path.exists(video_path):
                os.remove(video_path)


class TestLiveSourceTiming:
    """Test wall-clock timing for live sources (webcam/RTSP)."""

    def test_webcam_uses_wall_clock_not_video_time(self):
        """
        Mock a webcam source and verify that timestamps come from
        wall-clock (time.monotonic) rather than CAP_PROP_POS_MSEC.
        """
        # Mock cv2.VideoCapture for webcam index 0
        with patch("utils.video_source.cv2.VideoCapture") as MockCapture:
            mock_cap = MagicMock()
            MockCapture.return_value = mock_cap

            # Configure the mock
            mock_cap.isOpened.return_value = True
            mock_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 30.0,
                cv2.CAP_PROP_FRAME_COUNT: -1,  # live source
                cv2.CAP_PROP_POS_MSEC: -1.0,  # invalid for live
            }.get(prop, 0)

            # Simulate 5 frames with a small delay to differentiate timestamps
            call_count = [0]

            def read_with_delay():
                time.sleep(0.02)  # 20ms delay between frames
                call_count[0] += 1
                if call_count[0] <= 5:
                    return True, np.zeros((480, 640, 3), dtype=np.uint8)
                else:
                    return False, None

            mock_cap.read.side_effect = read_with_delay

            # Open and iterate (target_fps=0 disables frame skipping)
            with VideoSource(0, target_fps=0, imgsz=0) as vs:
                timestamps = []
                start_time = time.monotonic()
                for frame, ts in vs:
                    timestamps.append(ts)
                elapsed = time.monotonic() - start_time

            # Verify we got frames
            assert len(timestamps) == 5

            # Verify timestamps are monotonically increasing and in wall-clock range
            for i in range(1, len(timestamps)):
                assert timestamps[i] > timestamps[i - 1], "Timestamps must increase"

            # First timestamp should be near zero (relative to start)
            assert timestamps[0] < 0.1, f"First timestamp {timestamps[0]} should be near 0"

            # Last timestamp should be less than actual elapsed time
            assert timestamps[-1] < elapsed + 0.1, "Timestamps should track wall-clock"

    def test_rtsp_uses_wall_clock(self):
        """
        Verify that RTSP sources use wall-clock timing.
        """
        with patch("utils.video_source.cv2.VideoCapture") as MockCapture:
            mock_cap = MagicMock()
            MockCapture.return_value = mock_cap

            mock_cap.isOpened.return_value = True
            mock_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FPS: 25.0,
                cv2.CAP_PROP_FRAME_COUNT: -1,
                cv2.CAP_PROP_POS_MSEC: -1.0,  # RTSP doesn't support seeking
            }.get(prop, 0)

            frame_data = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
            def read_with_delay():
                time.sleep(0.02)
                return True, frame_data.pop(0) if frame_data else (False, None)

            mock_cap.read.side_effect = lambda *args: (time.sleep(0.02), (True, frame_data.pop(0)) if frame_data else (False, None))[1]

            with VideoSource("rtsp://example.com/stream", target_fps=0, imgsz=0) as vs:
                timestamps = []
                for frame, ts in vs:
                    timestamps.append(ts)

            # Verify timestamps start near 0 and increase
            assert len(timestamps) == 3
            assert timestamps[0] < 0.1
            assert timestamps[1] > timestamps[0]
            assert timestamps[2] > timestamps[1]


class TestVideoSourceProperties:
    """Test helper properties and source detection."""

    def test_is_file_detects_video_file(self):
        """Verify is_file returns True for file paths."""
        vs = VideoSource("data/videos/site.mp4", target_fps=15)
        assert vs.is_file is True

    def test_is_file_false_for_rtsp(self):
        """Verify is_file returns False for RTSP URLs."""
        vs = VideoSource("rtsp://192.168.1.100/stream", target_fps=15)
        assert vs.is_file is False

    def test_webcam_normalizes_string_to_int(self):
        """Verify that '0' is converted to int 0 for webcam."""
        vs = VideoSource("0", target_fps=15)
        assert vs._source == 0
        assert isinstance(vs._source, int)
