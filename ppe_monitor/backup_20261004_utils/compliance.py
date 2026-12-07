"""
compliance.py
-------------
PPE Compliance Analysis module for the Smart Construction Site Safety
Monitoring system.

Analyses a list of DetectionResult objects and produces a structured
compliance report containing per-item compliance rates, violation lists,
and per-worker summaries.
"""

from typing import List, Dict, Any

from utils.detector import DetectionResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

from config_loader import CFG
PPE_ITEMS: tuple = tuple(CFG.get("required_ppe", ["helmet", "vest", "goggles"]))

PPE_DISPLAY_NAMES: Dict[str, str] = {
    "helmet": "Helmet",
    "vest":   "Safety Vest",
    "gloves": "Gloves",
    "goggles": "Goggles",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _compliance_rate(detections: List[DetectionResult], ppe_item: str) -> float:
    """
    Calculate the compliance percentage for a single PPE item.

    Args:
        detections: List of DetectionResult objects.
        ppe_item:   Attribute name on DetectionResult (e.g. "helmet").

    Returns:
        Compliance percentage as a float in the range [0.0, 100.0].
        Returns 0.0 if the list is empty.
    """
    valid_detections = [d for d in detections if getattr(d, ppe_item) is not None]
    if not valid_detections:
        return 0.0
    compliant_count = sum(1 for d in valid_detections if getattr(d, ppe_item))
    return round((compliant_count / len(valid_detections)) * 100, 1)


def _build_worker_summary(detection: DetectionResult) -> Dict[str, Any]:
    """
    Build a summary dict for a single worker.

    Args:
        detection: A DetectionResult object for one worker.

    Returns:
        Dictionary with worker_id, ppe_status, missing_ppe, and is_compliant.
    """
    ppe_status: Dict[str, bool] = {
        PPE_DISPLAY_NAMES[item]: getattr(detection, item)
        for item in PPE_ITEMS
    }
    return {
        "worker_id":    detection.id,
        "ppe_status":   ppe_status,
        "missing_ppe":  detection.missing_ppe,
        "is_compliant": detection.is_compliant,
    }


# ---------------------------------------------------------------------------
# Primary Analysis Function
# ---------------------------------------------------------------------------

def analyse_compliance(detections: List[DetectionResult]) -> Dict[str, Any]:
    """
    Perform a full compliance analysis on a list of detection results.

    Args:
        detections: List of DetectionResult objects from the detector.

    Returns:
        A dictionary containing:
            - total_workers (int)
            - compliant_workers (int)
            - non_compliant_workers (int)
            - compliance_rates (dict): per-item compliance percentages
            - worker_summaries (list): per-worker PPE status
            - violations (list): human-readable violation strings
            - total_violations (int)
            - all_compliant (bool)
    """
    total_workers: int = len(detections)
    compliant_workers: int = sum(1 for d in detections if d.is_compliant)
    non_compliant_workers: int = total_workers - compliant_workers

    # Per-item compliance rates
    compliance_rates: Dict[str, float] = {
        PPE_DISPLAY_NAMES[item]: _compliance_rate(detections, item)
        for item in PPE_ITEMS
    }

    # Per-worker summaries
    worker_summaries: List[Dict[str, Any]] = [
        _build_worker_summary(d) for d in detections
    ]

    # Violation list — one entry per missing PPE item per worker
    violations: List[str] = []
    for detection in detections:
        for missing_item in detection.missing_ppe:
            violations.append(f"Worker {detection.id} is missing {missing_item}.")

    return {
        "total_workers":        total_workers,
        "compliant_workers":    compliant_workers,
        "non_compliant_workers": non_compliant_workers,
        "compliance_rates":     compliance_rates,
        "worker_summaries":     worker_summaries,
        "violations":           violations,
        "total_violations":     len(violations),
        "all_compliant":        total_workers > 0 and compliant_workers == total_workers,
    }


def build_recommendations(compliance_data: Dict[str, Any]) -> List[str]:
    """
    Generate actionable safety recommendations from compliance analysis data.

    Args:
        compliance_data: Output dictionary from `analyse_compliance`.

    Returns:
        A list of recommendation strings.
    """
    recommendations: List[str] = list(compliance_data["violations"])  # copy

    # Add aggregate recommendations based on compliance rates
    rates = compliance_data["compliance_rates"]

    THRESHOLD_CRITICAL = 60.0
    THRESHOLD_WARNING  = 85.0

    for ppe_name, rate in rates.items():
        if rate < THRESHOLD_CRITICAL:
            recommendations.append(
                f"{ppe_name} compliance is critically low ({rate}%). "
                f"Halt operations until all workers are equipped."
            )
        elif rate < THRESHOLD_WARNING:
            recommendations.append(
                f"{ppe_name} compliance is below acceptable levels ({rate}%). "
                f"Immediate corrective action required."
            )

    if compliance_data["all_compliant"]:
        recommendations.append(
            "All workers are fully compliant. Maintain current safety standards."
        )
    elif compliance_data["total_violations"] > 0:
        recommendations.append(
            "Improve PPE compliance before work resumes. "
            "Conduct a mandatory safety briefing."
        )

    return recommendations
