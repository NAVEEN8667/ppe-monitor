"""
tests/test_hungarian.py
-----------------------
Unit tests for the Hungarian PPE-to-person association algorithm.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from utils.hungarian_assoc import associate_hungarian


# ─── Helpers ─────────────────────────────────────────────────────────────────

def person(x1, y1, x2, y2, conf=0.9, tid=1):
    return {"box": [x1, y1, x2, y2], "conf": conf, "track_id": tid}

def ppe(x1, y1, x2, y2, key, conf=0.8):
    return {"box": [x1, y1, x2, y2], "conf": conf, "ppe_key": key}


# ─── Tests ───────────────────────────────────────────────────────────────────

class TestBasicAssociation:
    def test_helmet_clearly_inside_person(self):
        persons = [person(0, 0, 100, 200)]
        ppes    = [ppe(10, 5, 90, 50, "helmet")]
        workers = associate_hungarian(persons, ppes)
        assert len(workers) == 1
        assert workers[0]["helmet"] is True

    def test_vest_in_torso_zone(self):
        persons = [person(0, 0, 100, 200)]
        ppes    = [ppe(10, 60, 90, 130, "vest")]
        workers = associate_hungarian(persons, ppes)
        assert workers[0]["vest"] is True

    def test_item_outside_all_persons_rejected(self):
        persons = [person(0, 0, 100, 200)]
        ppes    = [ppe(400, 400, 480, 450, "helmet")]  # far away
        workers = associate_hungarian(persons, ppes)
        assert workers[0]["helmet"] is False  # no evidence → missing

    def test_no_ppe_returns_all_false(self):
        persons = [person(0, 0, 100, 200)]
        workers = associate_hungarian(persons, [])
        w = workers[0]
        assert w["helmet"] is False
        assert w["vest"]   is False
        assert w["goggles"] is False

    def test_no_persons_returns_empty(self):
        ppes = [ppe(10, 5, 90, 50, "helmet")]
        workers = associate_hungarian([], ppes)
        assert workers == []


class TestTwoWorkers:
    def test_two_workers_correct_assignment(self):
        # Two persons side by side
        p1 = person(0, 0, 80, 200, tid=1)
        p2 = person(200, 0, 280, 200, tid=2)
        # Helmet clearly over p1, vest clearly over p2
        h_ppe = ppe(10, 5, 70, 50, "helmet")
        v_ppe = ppe(210, 60, 270, 130, "vest")
        workers = associate_hungarian([p1, p2], [h_ppe, v_ppe])
        assert len(workers) == 2
        w1 = next(w for w in workers if w["id"] == 1)
        w2 = next(w for w in workers if w["id"] == 2)
        assert w1["helmet"] is True
        assert w2["vest"]   is True
        # Crossed items should NOT be assigned
        assert w1["vest"]   is False
        assert w2["helmet"] is False

    def test_capacity_one_helmet_per_person(self):
        """Two helmets cannot both be assigned to one person."""
        persons = [person(0, 0, 100, 200, tid=1)]
        ppes    = [
            ppe(5, 5, 95, 50, "helmet"),
            ppe(5, 5, 95, 50, "helmet"),  # duplicate
        ]
        workers = associate_hungarian(persons, ppes)
        # Should still have exactly one worker with helmet=True
        assert workers[0]["helmet"] is True


class TestOcclusion:
    def test_small_person_box_is_unknown(self):
        """Person box shorter than min_height → all items unknown (None)."""
        persons = [person(0, 0, 100, 20)]  # height=20 < default 40
        ppes    = [ppe(5, 0, 95, 15, "helmet")]
        workers = associate_hungarian(persons, ppes, min_height=40)
        # occluded=True → all None
        assert workers[0]["occluded"] is True
        assert workers[0]["helmet"] is None

    def test_normal_person_not_occluded(self):
        persons = [person(0, 0, 100, 200)]
        workers = associate_hungarian(persons, [], min_height=40)
        assert workers[0]["occluded"] is False


class TestNoHelmetViolation:
    def test_bare_head_sets_helmet_false(self):
        persons = [person(0, 0, 100, 200)]
        ppes    = [ppe(10, 5, 90, 40, "no_helmet")]
        workers = associate_hungarian(persons, ppes)
        assert workers[0]["helmet"] is False

    def test_helmet_overrides_no_helmet(self):
        """If a real helmet is assigned, no_helmet should not overwrite it."""
        persons = [person(0, 0, 100, 200)]
        ppes    = [
            ppe(10, 5,  90, 40, "helmet"),
            ppe(10, 5,  90, 40, "no_helmet"),
        ]
        workers = associate_hungarian(persons, ppes)
        assert workers[0]["helmet"] is True
