import sys
from pathlib import Path
import pandas as pd
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
from utils.video_source import VideoSource

vids = [
    "10810476-hd_1920_1080_30fps.mp4",
    "13751987_3840_2160_50fps.mp4",
    "19832492-hd_1920_1080_25fps.mp4",
    "7668157-hd_1080_1920_25fps.mp4",
    "8964731-uhd_3840_2160_25fps.mp4",
    "8965542-uhd_2160_3840_25fps.mp4"
]

model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))

all_durations = []
total_tracks = 0

for v in vids:
    vp = BASE_DIR / 'data/videos' / v
    if not vp.exists(): continue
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

all_durations = np.array(all_durations)
median = np.median(all_durations)
mean = np.mean(all_durations)

print(f"Total Unique Tracks (6 real videos, 300 frames): {total_tracks}")
print(f"Median Lifespan: {median:.2f} s")
print(f"Unweighted Mean Lifespan: {mean:.2f} s")
