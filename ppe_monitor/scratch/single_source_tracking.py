import sys
import glob
import os
import numpy as np
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
from utils.video_source import VideoSource

vids = sorted(glob.glob(str(BASE_DIR / 'data/videos/*.mp4')))
vids = [v for v in vids if 'gemini' not in v]

model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))

all_durations = []
total_tracks = 0

print("Processing videos...")
for v in vids:
    vp = Path(v)
    track_history = {}
    with VideoSource(str(vp), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx >= 300: break
            res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not res or res[0].boxes is None: continue
            for b in res[0].boxes:
                if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                    tid = int(b.id.item())
                    track_history.setdefault(tid, []).append(idx)
                    
    total_tracks += len(track_history)
    for frames in track_history.values():
        all_durations.append(len(frames) / 15.0)
    print(f"Video {vp.name}: {len(track_history)} tracks")

all_durations = np.array(all_durations)
median = np.median(all_durations)
mean = np.mean(all_durations)

print(f"\nTotal Unique Tracks (6 real videos, 300 frames): {total_tracks}")
print(f"Median Lifespan: {median:.2f} s")
print(f"Unweighted Mean Lifespan: {mean:.2f} s")
