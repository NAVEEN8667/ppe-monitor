# PHASE 1: Video Sampling Correctness Analysis

## Current Implementation (video_source.py:120)
```python
ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
```

## Issue Identified
**CRITICAL BUG:** The code uses `CAP_PROP_POS_MSEC` unconditionally for all sources.

### Problem:
- `CAP_PROP_POS_MSEC` returns -1 or 0 for live streams (webcam index 0, RTSP URLs)
- This will cause incorrect timestamp calculations for live sources
- Line 99 has `is_file` property that checks `not self._source.startswith("rtsp")` but it's not used in frames()

### Required Fix:
1. Detect if source is live (webcam or RTSP)
2. Use wall-clock timing (`time.monotonic()`) for live sources only
3. Keep deterministic video-time sampling (`CAP_PROP_POS_MSEC`) for files

### Code Paths to Quote:
- **File detection:** Line 99: `return isinstance(self._source, str) and not self._source.startswith("rtsp")`
- **Webcam detection:** Line 46: `if isinstance(source, str) and source.strip().isdigit(): source = int(source.strip())`
- **Timestamp assignment:** Line 120: `ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0`

## Status: NOT YET FIXED - REQUIRES CORRECTION
