import os
import cv2
from pathlib import Path
import csv
from ultralytics import YOLO
import sys

BASE_DIR = Path("d:/edu/finalyr/praneetha/ppe_monitor")
sys.path.insert(0, str(BASE_DIR))

from utils.video_source import VideoSource
from utils.compliance_tracker import ComplianceTracker

# We will run the exact same logic as in the pipeline but focus on logging track 4.
def extract_track4():
    video_path = BASE_DIR / "data" / "videos" / "10810476-hd_1920_1080_30fps.mp4"
    if not video_path.exists():
        vids = list((BASE_DIR / "data" / "videos").glob("10810476-hd*"))
        if vids:
            video_path = vids[0]
        else:
            print("Video not found.")
            return

    model = YOLO(BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    csv_path = BASE_DIR / "results" / "flicker_track_log.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "track_present", "raw_status", "debounced_status"])
        
        tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5, on_open=lambda x: None, on_close=lambda x: None)
        
        with VideoSource(str(video_path), target_fps=15, imgsz=640) as vs:
            last_ts = 0.0
            for idx, (frame, vid_ts) in enumerate(vs):
                if idx >= 300: break
                dt = vid_ts - last_ts if idx > 0 else 1/15.0
                last_ts = vid_ts
                
                results = model.track(frame, conf=0.30, iou=0.45, device=device, tracker="bytetrack.yaml", persist=True, verbose=False)
                
                if not results or results[0].boxes is None:
                    continue
                
                person_boxes = []
                ppe_items = []
                
                from utils.yolo_backend import CLASS_TO_PPE_KEY, PERSON_CLASS_NAMES
                for b in results[0].boxes:
                    cls_name = model.names[int(b.cls.item())].lower()
                    conf_val = float(b.conf.item())
                    tid = int(b.id.item()) if b.id is not None else -1
                    xyxy = b.xyxy[0].tolist()
                    
                    if cls_name in PERSON_CLASS_NAMES:
                        person_boxes.append({"box": xyxy, "conf": conf_val, "track_id": tid})
                    else:
                        ppe_key = CLASS_TO_PPE_KEY.get(cls_name)
                        if ppe_key:
                            ppe_items.append({"box": xyxy, "conf": conf_val, "ppe_key": ppe_key})
                            
                from utils.hungarian_assoc import associate_hungarian
                workers = associate_hungarian(person_boxes, ppe_items, min_score=0.25, pad_top=0.10, min_height=40)
                
                # Check for track ID 4
                w4 = next((w for w in workers if w.get("track_id") == 4), None)
                if w4:
                    occluded = w4.get("occluded", False)
                    item = "helmet"
                    val = w4.get(item)
                    if occluded or val is None:
                        raw_status = "unknown"
                    elif val:
                        raw_status = "ok"
                    else:
                        raw_status = "violation"
                        
                    tracker.update(4, item, raw_status, vid_ts, dt)
                    
                    st = tracker._states.get(4, {}).get(item)
                    if st:
                        from utils.compliance_tracker import TrackState
                        if st.state == TrackState.VIOLATING or st.state == TrackState.CLEARING:
                            deb_status = "violation"
                        else:
                            deb_status = "ok"
                    else:
                        deb_status = "ok"
                        
                    writer.writerow([vid_ts, "yes", raw_status, deb_status])
                else:
                    writer.writerow([vid_ts, "no", "absent", "absent"])

if __name__ == "__main__":
    extract_track4()
