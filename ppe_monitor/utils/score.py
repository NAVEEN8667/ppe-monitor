"""
score.py
--------
Safety Score Calculator for the Smart Construction Site Safety Monitoring system.

Implements a deduction-based scoring algorithm that assigns a 0-100 safety
score and a categorical risk status to a set of detection results.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple

from utils.detector import DetectionResult


# ---------------------------------------------------------------------------
# Scoring Configuration
# ---------------------------------------------------------------------------

# Penalty deducted per worker per missing PPE item
PENALTY_MAP: Dict[str, int] = {
    "helmet":  15,
    "vest":    15,
    "gloves":  10,
    "goggles": 10,
}

# Risk thresholds (lower_bound_inclusive, upper_bound_inclusive) -> label
RISK_LEVELS: List[Tuple[int, int, str]] = [
    (90, 100, "Excellent"),
    (75, 89,  "Good"),
    (50, 74,  "Moderate Risk"),
    (0,  49,  "Critical"),
]

PERFECT_SCORE: int = 100
MINIMUM_SCORE: int = 0


# ---------------------------------------------------------------------------
# Data Transfer Object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SafetyScoreResult:
    """Immutable container for a safety score calculation result."""

    score:            int
    status:           str
    total_deductions: int
    penalty_breakdown: Dict[str, int]

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary for JSON responses."""
        return {
            "score":             self.score,
            "status":            self.status,
            "total_deductions":  self.total_deductions,
            "penalty_breakdown": self.penalty_breakdown,
        }


# ---------------------------------------------------------------------------
# Core Functions
# ---------------------------------------------------------------------------

def _resolve_risk_status(score: int) -> str:
    """
    Map a numeric score to a categorical risk label.

    Args:
        score: Integer score in the range [0, 100].

    Returns:
        A string risk label (e.g. "Excellent", "Critical").
    """
    for lower, upper, label in RISK_LEVELS:
        if lower <= score <= upper:
            return label
    return "Critical"  # Fallback safety net


def calculate_safety_score(detections: List[DetectionResult]) -> SafetyScoreResult:
    """
    Compute a safety score for a set of PPE detection results.

    Algorithm:
        - Start at PERFECT_SCORE (100).
        - For each worker, deduct points for each missing PPE item.
        - Total deductions are applied as a *per-worker average* so that
          the score is normalised and comparable across sites of different sizes.
        - Score is clamped to [0, 100].

    Args:
        detections: List of DetectionResult objects.

    Returns:
        A SafetyScoreResult dataclass with score, status, and breakdown.
    """
    if not detections:
        return SafetyScoreResult(
            score=PERFECT_SCORE,
            status="Excellent",
            total_deductions=0,
            penalty_breakdown={k: 0 for k in PENALTY_MAP},
        )

    # Tally raw deductions per PPE type across all workers
    penalty_breakdown: Dict[str, int] = {ppe: 0 for ppe in PENALTY_MAP}

    for detection in detections:
        for ppe_item, penalty in PENALTY_MAP.items():
            if getattr(detection, ppe_item) is False:
                penalty_breakdown[ppe_item] += penalty

    total_raw_deductions: int = sum(penalty_breakdown.values())

    # Normalise: average deduction per worker keeps score scale consistent
    avg_deduction: float = total_raw_deductions / len(detections)

    raw_score: float = PERFECT_SCORE - avg_deduction
    final_score: int = max(MINIMUM_SCORE, min(PERFECT_SCORE, round(raw_score)))

    return SafetyScoreResult(
        score=final_score,
        status=_resolve_risk_status(final_score),
        total_deductions=total_raw_deductions,
        penalty_breakdown=penalty_breakdown,
    )


def score_colour(status: str) -> str:
    """
    Return a Bootstrap colour class for a given risk status label.

    Args:
        status: Risk status string (e.g. "Excellent", "Good").

    Returns:
        A Bootstrap contextual colour string (e.g. "success", "danger").
    """
    colour_map: Dict[str, str] = {
        "Excellent":     "success",
        "Good":          "info",
        "Moderate Risk": "warning",
        "Critical":      "danger",
    }
    return colour_map.get(status, "secondary")
