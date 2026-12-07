import json
import pytest
from pathlib import Path

def test_gt_schema_parse():
    gt_path = Path("data/gt_example.json")
    assert gt_path.exists(), "Dummy GT file missing"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    assert isinstance(data, list)
    assert len(data) > 0
    
    # Exclude metadata notes
    entries = [d for d in data if "_note" not in d]
    
    for item in entries:
        assert "video" in item
        assert "frame" in item
        assert "track_id" in item
        assert "bbox" in item
        assert len(item["bbox"]) == 4
        
        # Check PPE fields
        for ppe in ["helmet", "vest", "goggles"]:
            assert ppe in item
            assert item[ppe] is True or item[ppe] is False or item[ppe] is None
