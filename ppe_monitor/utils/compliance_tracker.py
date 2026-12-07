"""
compliance_tracker.py
---------------------
Time-based hysteresis / debouncing for PPE violation events.

Phase 3 — Debounced compliance events

State machine per (track_id, ppe_item):
    COMPLIANT   → waits onset_seconds of VIOLATION frames → VIOLATING
    VIOLATING   → logs the event, stays in VIOLATING
    VIOLATING   → waits clear_seconds of COMPLIANT frames → COMPLIANT
    UNKNOWN     → never opens or closes a violation (occluded / unseen)

Frame-level status:  "ok" | "violation" | "unknown"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class TrackState(Enum):
    COMPLIANT = "compliant"
    ONSET     = "onset"       # potential violation accumulating
    VIOLATING = "violating"
    CLEARING  = "clearing"    # potential clear accumulating


@dataclass
class ViolationEvent:
    """Represents a single debounced violation opening or closing."""
    track_id:     int
    item:         str
    event_type:   str       # "open" | "close"
    timestamp:    float     # monotonic seconds


@dataclass
class _ItemState:
    """Per-(track_id, item) state machine."""
    state:         TrackState = TrackState.COMPLIANT
    onset_elapsed: float = 0.0    # seconds accumulating toward onset
    clear_elapsed: float = 0.0    # seconds accumulating toward clear


class ComplianceTracker:
    """
    Tracks per-worker, per-item PPE compliance across video frames with
    time-based hysteresis to suppress flickering detections.

    Args:
        onset_seconds: Violation must persist this long to be logged.
        clear_seconds: Compliance must persist this long to close a violation.
        on_open:  Optional callback(ViolationEvent) called when a violation opens.
        on_close: Optional callback(ViolationEvent) called when a violation closes.
    """

    def __init__(
        self,
        onset_seconds: float = 2.0,
        clear_seconds: float = 1.5,
        on_open:  Optional[Callable[[ViolationEvent], None]] = None,
        on_close: Optional[Callable[[ViolationEvent], None]] = None,
    ) -> None:
        self._onset   = onset_seconds
        self._clear   = clear_seconds
        self._on_open  = on_open
        self._on_close = on_close

        # _states[track_id][item] = _ItemState
        self._states: Dict[int, Dict[str, _ItemState]] = {}
        # Open violation timestamps: (track_id, item) → open_time
        self._open_violations: Dict[Tuple[int, str], float] = {}

    # ---------------------------------------------------------------- public

    def update(
        self,
        track_id:  int,
        item:      str,
        status:    str,      # "ok" | "violation" | "unknown"
        timestamp: float,    # current time (seconds, monotonic or video time)
        dt:        float,    # elapsed seconds since last frame
    ) -> None:
        """
        Update the state machine for one (track_id, item) pair.

        Args:
            track_id:  Stable ByteTrack worker ID.
            item:      PPE item name ("helmet", "vest", etc.).
            status:    Frame-level detection status.
            timestamp: Current time in seconds.
            dt:        Time elapsed since last call (for debounce accumulation).
        """
        if status == "unknown":
            # Unknown never progresses the state machine in either direction.
            return

        if track_id not in self._states:
            self._states[track_id] = {}
        if item not in self._states[track_id]:
            self._states[track_id][item] = _ItemState()

        s = self._states[track_id][item]

        if status == "violation":
            self._handle_violation(s, track_id, item, timestamp, dt)
        else:  # "ok"
            self._handle_ok(s, track_id, item, timestamp, dt)

    def active_violations(self) -> List[Tuple[int, str, float]]:
        """Return [(track_id, item, open_timestamp), ...] for open violations."""
        return [
            (tid, itm, ts)
            for (tid, itm), ts in self._open_violations.items()
        ]

    def is_violating(self, track_id: int, item: str) -> bool:
        return (track_id, item) in self._open_violations

    def remove_track(self, track_id: int) -> None:
        """Clean up state for a track that has been lost."""
        self._states.pop(track_id, None)
        to_close = [(tid, itm) for tid, itm in self._open_violations if tid == track_id]
        for key in to_close:
            del self._open_violations[key]

    # ---------------------------------------------------------------- private

    def _handle_violation(
        self,
        s: _ItemState,
        track_id: int,
        item: str,
        ts: float,
        dt: float,
    ) -> None:
        if s.state == TrackState.COMPLIANT:
            s.state = TrackState.ONSET
            s.onset_elapsed = dt
            s.clear_elapsed = 0.0

        elif s.state == TrackState.ONSET:
            s.onset_elapsed += dt
            if s.onset_elapsed >= self._onset:
                self._open_violation(track_id, item, ts)
                s.state = TrackState.VIOLATING

        elif s.state == TrackState.VIOLATING:
            s.clear_elapsed = 0.0  # Reset clear timer

        elif s.state == TrackState.CLEARING:
            # Violation came back during clearing → stay VIOLATING
            s.state = TrackState.VIOLATING
            s.clear_elapsed = 0.0

    def _handle_ok(
        self,
        s: _ItemState,
        track_id: int,
        item: str,
        ts: float,
        dt: float,
    ) -> None:
        if s.state in (TrackState.COMPLIANT,):
            s.onset_elapsed = 0.0  # Reset onset timer on any compliance

        elif s.state == TrackState.ONSET:
            # Not sustained enough → reset
            s.state = TrackState.COMPLIANT
            s.onset_elapsed = 0.0

        elif s.state == TrackState.VIOLATING:
            s.state = TrackState.CLEARING
            s.clear_elapsed = dt

        elif s.state == TrackState.CLEARING:
            s.clear_elapsed += dt
            if s.clear_elapsed >= self._clear:
                self._close_violation(track_id, item, ts)
                s.state = TrackState.COMPLIANT
                s.clear_elapsed = 0.0

    def _open_violation(self, track_id: int, item: str, ts: float) -> None:
        key = (track_id, item)
        if key not in self._open_violations:
            self._open_violations[key] = ts
            event = ViolationEvent(
                track_id=track_id, item=item,
                event_type="open", timestamp=ts,
            )
            log.info("VIOLATION OPEN — worker %d missing %s at %.2fs", track_id, item, ts)
            if self._on_open:
                try:
                    self._on_open(event)
                except Exception:
                    log.exception("on_open callback raised")

    def _close_violation(self, track_id: int, item: str, ts: float) -> None:
        key = (track_id, item)
        if key in self._open_violations:
            del self._open_violations[key]
            event = ViolationEvent(
                track_id=track_id, item=item,
                event_type="close", timestamp=ts,
            )
            log.info("VIOLATION CLOSE — worker %d item %s at %.2fs", track_id, item, ts)
            if self._on_close:
                try:
                    self._on_close(event)
                except Exception:
                    log.exception("on_close callback raised")
