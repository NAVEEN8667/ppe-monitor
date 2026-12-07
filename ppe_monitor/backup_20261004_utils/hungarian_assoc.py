"""
hungarian_assoc.py
------------------
Hungarian-matching PPE-to-person association.

Phase 2 — Robust PPE-to-person association

Replaces the naive nearest-box logic in yolo_backend.py with a scored
bipartite matching that handles overlapping workers and occlusion.

Key ideas:
  - Score = containment(ppe_box, padded_person_box)
             × body_zone_prior(ppe_class, relative_y_in_person)
             × horizontal_centre_check
  - Hungarian (scipy.optimize.linear_sum_assignment) is run per PPE class.
  - Capacity enforcement: 1 helmet, 1 vest, 1 goggles per person; 2 gloves.
  - Tri-state status per item: "ok" | "violation" | "unknown"
    - unknown: person box too small, clipped at frame edge, or no evidence either way.
    - violation: positive bare-head evidence, or item definitively missing on a fully-visible worker.
    - ok: matching PPE item was assigned.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Body zone priors: fraction of person box height where each item is expected.
# Format: (centre_y_fraction_low, centre_y_fraction_high)
BODY_ZONE: Dict[str, Tuple[float, float]] = {
    "helmet":   (0.0, 0.25),    # top of person
    "goggles":  (0.0, 0.30),    # near head
    "vest":     (0.20, 0.75),   # torso
    "gloves":   (0.40, 1.00),   # lower body / hands
    "no_helmet": (0.0, 0.20),   # bare head — top only
}

# Maximum capacity per person per item
ITEM_CAPACITY: Dict[str, int] = {
    "helmet":   1,
    "vest":     1,
    "goggles":  1,
    "gloves":   2,
    "no_helmet": 1,
}

# Minimum score below which an assignment is rejected (from config default)
DEFAULT_MIN_SCORE: float = 0.25

# Person box is extended upward by this fraction of its height so helmets
# slightly above the head still count.
DEFAULT_PAD_TOP: float = 0.10

# Person boxes shorter than this are treated as occluded / unknown.
DEFAULT_MIN_HEIGHT: int = 40


# ---------------------------------------------------------------------------
# Box helpers
# ---------------------------------------------------------------------------

def _padded_box(box: List[float], pad_top: float) -> List[float]:
    """Return [x1, y1_padded, x2, y2] with top extended."""
    x1, y1, x2, y2 = box
    h = y2 - y1
    return [x1, y1 - pad_top * h, x2, y2]


def _containment(inner: List[float], outer: List[float]) -> float:
    """
    Fraction of *inner* box that lies inside *outer* box.
    Returns 0.0 if no overlap, 1.0 if fully inside.
    """
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer

    inter_x1 = max(ix1, ox1)
    inter_y1 = max(iy1, oy1)
    inter_x2 = min(ix2, ox2)
    inter_y2 = min(iy2, oy2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area  = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    inner_area  = max((ix2 - ix1) * (iy2 - iy1), 1e-6)
    return min(inter_area / inner_area, 1.0)


def _zone_prior(
    ppe_key: str,
    ppe_box: List[float],
    person_box: List[float],
) -> float:
    """
    Returns a multiplier [0, 1] based on whether the PPE item centre falls
    in the expected body zone of the person box.
    """
    zone = BODY_ZONE.get(ppe_key)
    if zone is None:
        return 0.5  # unknown item → neutral

    _, py1, _, py2 = person_box
    ph = max(py2 - py1, 1e-6)
    ppe_cy = (ppe_box[1] + ppe_box[3]) / 2.0
    rel_y = (ppe_cy - py1) / ph  # 0 = top of person, 1 = bottom

    low, high = zone
    if low <= rel_y <= high:
        return 1.0
    # Soft penalty outside zone
    dist = min(abs(rel_y - low), abs(rel_y - high))
    return max(0.0, 1.0 - dist * 4.0)  # falls off over 0.25 of person height


def _horiz_inside(ppe_box: List[float], person_box: List[float]) -> float:
    """1.0 if PPE horizontal centre is within the person box, else 0.5."""
    ppe_cx   = (ppe_box[0] + ppe_box[2]) / 2.0
    px1, _, px2, _ = person_box
    return 1.0 if px1 <= ppe_cx <= px2 else 0.5


def _score(
    ppe_key: str,
    ppe_box: List[float],
    person_box: List[float],
    pad_top: float,
) -> float:
    """Composite association score in [0, 1]."""
    padded = _padded_box(person_box, pad_top)
    cont   = _containment(ppe_box, padded)
    if cont == 0.0:
        return 0.0  # No overlap at all → reject immediately
    zone   = _zone_prior(ppe_key, ppe_box, person_box)
    horiz  = _horiz_inside(ppe_box, person_box)
    return cont * zone * horiz


# ---------------------------------------------------------------------------
# Main association function
# ---------------------------------------------------------------------------

def associate_hungarian(
    person_boxes:  List[Dict[str, Any]],
    ppe_detections: List[Dict[str, Any]],
    min_score: float = DEFAULT_MIN_SCORE,
    pad_top:   float = DEFAULT_PAD_TOP,
    min_height: int  = DEFAULT_MIN_HEIGHT,
) -> List[Dict[str, Any]]:
    """
    Associate PPE detections to person boxes using Hungarian matching.

    Args:
        person_boxes:   List of {"box": [x1,y1,x2,y2], "conf": float}.
        ppe_detections: List of {"box": [x1,y1,x2,y2], "conf": float, "ppe_key": str}.
        min_score:      Threshold below which assignments are rejected.
        pad_top:        Upward padding fraction for person boxes.
        min_height:     Persons shorter than this are flagged as unknown.

    Returns:
        List of per-worker dicts:
        {
            "id": int,
            "helmet":  bool | None,   # None = unknown
            "vest":    bool | None,
            "gloves":  bool | None,
            "goggles": bool | None,
            "box":     [x1, y1, x2, y2],
            "occluded": bool,
        }
    """
    if not person_boxes:
        return []

    n_persons = len(person_boxes)

    # Separate PPE items from no-helmet (violation markers)
    ppe_items     = [d for d in ppe_detections if d["ppe_key"] != "no_helmet"]
    no_helmet_det = [d for d in ppe_detections if d["ppe_key"] == "no_helmet"]

    # Initialise worker records
    workers: List[Dict[str, Any]] = []
    for idx, p in enumerate(person_boxes, start=1):
        ph = p["box"][3] - p["box"][1]
        occluded = ph < min_height
        print(f"DEBUG: Person {idx} box={p['box']} ph={ph} min_height={min_height} occluded={occluded}")
        workers.append({
            "id":       idx,
            "track_id": p.get("track_id", -1),
            "helmet":   None,   # unknown until assigned
            "vest":     None,
            "gloves":   None,
            "goggles":  None,
            "box":      p["box"],
            "occluded": occluded,
        })

    # ── Hungarian matching per PPE class ────────────────────────────────────
    # Group ppe_items by class
    by_class: Dict[str, List[int]] = {}
    for i, det in enumerate(ppe_items):
        key = det["ppe_key"]
        by_class.setdefault(key, []).append(i)

    assigned: Dict[str, List[int]] = {k: [] for k in ITEM_CAPACITY}  # person_idx → list

    for ppe_key, det_indices in by_class.items():
        if ppe_key not in ("helmet", "vest", "gloves", "goggles"):
            continue

        capacity = ITEM_CAPACITY.get(ppe_key, 1)
        n_dets   = len(det_indices)

        # Build score matrix [n_dets × (n_persons × capacity)]
        n_cols  = n_persons * capacity
        # Add dummy columns (one per det) for unassigned slots
        n_total = n_cols + n_dets
        cost    = np.zeros((n_dets, n_total), dtype=np.float64)

        for di, orig_idx in enumerate(det_indices):
            ppe_box = ppe_items[orig_idx]["box"]
            for pi, person in enumerate(person_boxes):
                s = _score(ppe_key, ppe_box, person["box"], pad_top)
                for cap_slot in range(capacity):
                    col = pi * capacity + cap_slot
                    cost[di, col] = s
            # Dummy columns get score 0 (lowest possible)

        # Maximise by negating
        row_ind, col_ind = linear_sum_assignment(-cost)

        for di, ci in zip(row_ind, col_ind):
            if ci >= n_cols:
                continue  # Assigned to dummy → no match
            person_idx = ci // capacity
            s = cost[di, ci]
            if s < min_score:
                continue
            # Mark the PPE item as present on this worker
            if workers[person_idx]["occluded"]:
                continue  # Do not assign to occluded workers
            workers[person_idx][ppe_key] = True

    # ── Resolve no-helmet detections → helmet=False ──────────────────────────
    for nh_det in no_helmet_det:
        best_score = 0.0
        best_pi    = -1
        for pi, person in enumerate(person_boxes):
            s = _score("no_helmet", nh_det["box"], person["box"], pad_top)
            if s > best_score:
                best_score = s
                best_pi    = pi
        if best_pi >= 0 and best_score >= min_score:
            w = workers[best_pi]
            if not w["occluded"] and w["helmet"] is None:
                # Only set False if no positive helmet already assigned
                w["helmet"] = False

    # ── Finalise: for fully-visible workers, None → False (missing = violation)
    from config_loader import CFG
    required_ppe = CFG.get("required_ppe", ["helmet", "vest", "goggles"])
    for w in workers:
        if w["occluded"]:
            continue
        for item in required_ppe:
            if w[item] is None:
                w[item] = False  # No PPE evidence → treat as missing

    # Normalise to the expected format (bool; None for gloves since model has
    # no gloves class — the caller decides what to do with None)
    return workers
