import os
import cv2
from pathlib import Path
import pandas as pd
from ultralytics import YOLO
import sys

BASE_DIR = Path("d:/edu/finalyr/praneetha/ppe_monitor")
sys.path.insert(0, str(BASE_DIR))
from utils.video_source import VideoSource

df = pd.read_csv(BASE_DIR / 'results' / 'flicker_track_log.csv')
raw = df['raw_status'].tolist()
ts_list = df['timestamp'].tolist()

toggle_indices = []
for i in range(1, len(raw)):
    if raw[i] != raw[i-1]:
        toggle_indices.append(i)

if not toggle_indices:
    print("No toggles found. Deleting folder.")
    import shutil
    shutil.rmtree(BASE_DIR / 'results' / 'flicker_frames', ignore_errors=True)
    sys.exit(0)

target_ts = [ts_list[i] for i in toggle_indices[:4]]
print(f"Target timestamps: {target_ts}")

flicker_dir = BASE_DIR / 'results' / 'flicker_frames'
flicker_dir.mkdir(parents=True, exist_ok=True)

video_path = BASE_DIR / "data" / "videos" / "10810476-hd_1920_1080_30fps.mp4"
model = YOLO(BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt")

saved_count = 0
with VideoSource(str(video_path), target_fps=15, imgsz=640) as vs:
    for idx, (frame, vid_ts) in enumerate(vs):
        if saved_count >= len(target_ts):
            break
        # Check if this vid_ts is one of our targets (within small epsilon)
        if any(abs(vid_ts - t) < 0.01 for t in target_ts):
            results = model.track(frame, conf=0.30, iou=0.45, device="cuda", tracker="bytetrack.yaml", persist=True, verbose=False)
            if results and results[0].boxes is not None:
                res = results[0]
                box = None
                for b in res.boxes:
                    cname = model.names[int(b.cls.item())].lower()
                    if cname == 'person' and b.id is not None and int(b.id.item()) == 4:
                        box = b.xyxy[0].tolist()
                        break
                
                annotated = frame.copy()
                if box:
                    x1, y1, x2, y2 = [int(v) for v in box]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(annotated, f"Track 4 - TS: {vid_ts:.2f}s", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                
                out_path = flicker_dir / f"frame_{idx}_ts_{vid_ts:.2f}.jpg"
                cv2.imwrite(str(out_path), annotated)
                print(f"Saved {out_path} (Index: {idx})")
                saved_count += 1
