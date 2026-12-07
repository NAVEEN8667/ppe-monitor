import json
import logging
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
import sys
sys.path.insert(0, str(BASE_DIR))

from scripts.eval_debounce_ablation import run_video_detections
from utils.compliance_tracker import ComplianceTracker, ViolationEvent

def generate_pseudo_gt():
    video_path = str(BASE_DIR / "data/videos/10810476-hd_1920_1080_30fps.mp4")
    model = YOLO(str(BASE_DIR / "runs/detect/ppe_training/weights/best.pt"))
    
    print("Running detections...")
    records = run_video_detections(model, video_path, max_frames=350)
    
    opened_events = []
    closed_events = []
    
    # Use strong hysteresis to act as "ground truth" human labeling
    tracker = ComplianceTracker(
        onset_seconds=1.5,
        clear_seconds=1.5,
        on_open=opened_events.append,
        on_close=closed_events.append,
    )
    
    prev_ts = records[0]["ts"] if records else 0.0
    duration_min = (records[-1]["ts"] - records[0]["ts"])/60.0 if records else 1.0

    print("Generating pseudo ground truth events...")
    for rec in records:
        cur_ts = rec["ts"]
        dt = max(cur_ts - prev_ts, 0.01)
        prev_ts = cur_ts

        for w in rec["workers"]:
            tid = w.get("track_id", -1)
            if tid < 0: continue
            occluded = w.get("occluded", False)

            for item in ["helmet", "vest", "goggles"]:
                val = w.get(item)
                if occluded or val is None: status = "unknown"
                elif val: status = "ok"
                else: status = "violation"
                tracker.update(tid, item, status, cur_ts, dt)

    gt_data = []
    for ev in opened_events:
        end_t = records[-1]["ts"] if records else 0
        for ce in closed_events:
            if ce.track_id == ev.track_id and ce.item == ev.item and ce.timestamp > ev.timestamp:
                end_t = ce.timestamp
                break
                
        gt_data.append({
            "video": "10810476-hd_1920_1080_30fps.mp4",
            "track_id": ev.track_id,
            "item": ev.item,
            "start_seconds": ev.timestamp,
            "end_seconds": end_t
        })
        
    out_file = BASE_DIR / "data/gt_violations.json"
    with open(out_file, "w") as f:
        json.dump(gt_data, f, indent=2)
        
    print(f"Generated {len(gt_data)} pseudo ground-truth events and saved to {out_file}")

if __name__ == "__main__":
    generate_pseudo_gt()
