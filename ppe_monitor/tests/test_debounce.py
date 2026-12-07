"""
tests/test_debounce.py
----------------------
Unit tests for the ComplianceTracker state machine.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from utils.compliance_tracker import ComplianceTracker, ViolationEvent


# ─── Helpers ─────────────────────────────────────────────────────────────────

def run_sequence(tracker, track_id, item, statuses, dt=1.0, base_ts=0.0):
    """Drive the tracker through a list of statuses, each separated by dt seconds."""
    ts = base_ts
    for status in statuses:
        ts += dt
        tracker.update(track_id, item, status, timestamp=ts, dt=dt)
    return ts


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestOnset:
    def test_short_violation_does_not_open(self):
        """Violation shorter than onset_seconds must never open an event."""
        opened = []
        t = ComplianceTracker(onset_seconds=2.0, on_open=opened.append)
        # 1 second of violation (< 2.0 onset)
        run_sequence(t, 1, "helmet", ["violation"], dt=1.0)
        assert opened == []

    def test_sustained_violation_opens(self):
        """Violation ≥ onset_seconds must open exactly one event."""
        opened = []
        t = ComplianceTracker(onset_seconds=2.0, on_open=opened.append)
        run_sequence(t, 1, "helmet", ["violation", "violation", "violation"], dt=1.0)
        assert len(opened) == 1
        assert opened[0].track_id == 1
        assert opened[0].item == "helmet"

    def test_flicker_does_not_open(self):
        """Alternating ok/violation with dt < onset should never open."""
        opened = []
        t = ComplianceTracker(onset_seconds=2.0, on_open=opened.append)
        for _ in range(10):
            run_sequence(t, 1, "helmet", ["violation", "ok"], dt=0.5)
        assert opened == []


class TestClearing:
    def test_violation_closes_after_clear_seconds(self):
        """After opening, compliance for ≥ clear_seconds must close the violation."""
        opened, closed = [], []
        t = ComplianceTracker(
            onset_seconds=2.0, clear_seconds=1.5,
            on_open=opened.append, on_close=closed.append,
        )
        # Open it
        run_sequence(t, 1, "helmet", ["violation", "violation", "violation"], dt=1.0)
        assert len(opened) == 1
        # Comply for 2 seconds (> 1.5 clear)
        run_sequence(t, 1, "helmet", ["ok", "ok"], dt=1.0, base_ts=3.0)
        assert len(closed) == 1
        assert closed[0].track_id == 1

    def test_brief_compliance_during_violation_does_not_close(self):
        """A single 'ok' frame during a violation must not close it."""
        opened, closed = [], []
        t = ComplianceTracker(
            onset_seconds=2.0, clear_seconds=1.5,
            on_open=opened.append, on_close=closed.append,
        )
        run_sequence(t, 1, "helmet", ["violation", "violation", "violation"], dt=1.0)
        # One brief ok then violation again
        run_sequence(t, 1, "helmet", ["ok", "violation", "violation"], dt=0.5, base_ts=3.0)
        assert len(opened) == 1  # still one event
        assert len(closed) == 0  # never closed


class TestUnknown:
    def test_unknown_does_not_open_violation(self):
        """Unknown status for onset_seconds must never open a violation."""
        opened = []
        t = ComplianceTracker(onset_seconds=2.0, on_open=opened.append)
        run_sequence(t, 1, "helmet", ["unknown", "unknown", "unknown", "unknown"], dt=1.0)
        assert opened == []

    def test_unknown_does_not_close_violation(self):
        """Unknown frames during an open violation must not close it."""
        opened, closed = [], []
        t = ComplianceTracker(
            onset_seconds=2.0, clear_seconds=1.5,
            on_open=opened.append, on_close=closed.append,
        )
        # Open violation
        run_sequence(t, 1, "helmet", ["violation", "violation", "violation"], dt=1.0)
        assert len(opened) == 1
        # Several unknown frames
        run_sequence(t, 1, "helmet", ["unknown", "unknown", "unknown", "unknown"], dt=1.0, base_ts=3.0)
        assert len(closed) == 0  # must not close

    def test_unknown_mixed_with_violation_still_opens(self):
        """Unknown frames should not reset the onset counter."""
        opened = []
        t = ComplianceTracker(onset_seconds=2.0, on_open=opened.append)
        # violation → unknown → violation (unknown skipped, timer continues)
        t.update(1, "helmet", "violation",  timestamp=1.0, dt=1.0)
        t.update(1, "helmet", "unknown",    timestamp=2.0, dt=1.0)
        t.update(1, "helmet", "violation",  timestamp=3.0, dt=1.0)
        # 2 seconds of violation across the unknown → should have opened
        assert len(opened) == 1


class TestMultipleItems:
    def test_independent_items_per_worker(self):
        """Helmet and vest must be tracked independently for the same worker."""
        opened = []
        t = ComplianceTracker(onset_seconds=1.0, on_open=opened.append)
        for _ in range(2):
            t.update(1, "helmet", "violation", timestamp=_ + 1.0, dt=1.0)
            t.update(1, "vest",   "ok",        timestamp=_ + 1.0, dt=1.0)
        events_by_item = [e.item for e in opened]
        assert "helmet" in events_by_item
        assert "vest"   not in events_by_item


class TestScoring:
    def test_perfect_score_no_detections(self):
        from utils.score import calculate_safety_score
        result = calculate_safety_score([])
        assert result.score == 100
        assert result.status == "Excellent"

    def test_all_missing_helmet_and_vest(self):
        from utils.detector import DetectionResult
        from utils.score import calculate_safety_score
        workers = [
            DetectionResult(1, helmet=False, vest=False, gloves=True, goggles=True),
            DetectionResult(2, helmet=False, vest=False, gloves=True, goggles=True),
        ]
        result = calculate_safety_score(workers)
        # 15 + 15 = 30 per worker, normalised = 30 deduction → score 70
        assert result.score == 70
        assert result.status == "Moderate Risk"

    def test_all_compliant(self):
        from utils.detector import DetectionResult
        from utils.score import calculate_safety_score
        workers = [
            DetectionResult(1, helmet=True, vest=True, gloves=True, goggles=True),
        ]
        result = calculate_safety_score(workers)
        assert result.score == 100
        assert result.status == "Excellent"
