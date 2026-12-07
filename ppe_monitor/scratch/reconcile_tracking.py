import sys
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))

from ultralytics import YOLO
from utils.video_source import VideoSource

vids = [
    "10810476-hd_1920_1080_30fps.mp4",
    "13751987-uhd_3840_2160_50fps.mp4",
    "19832492-hd_1920_1080_25fps.mp4",
    "7668157-hd_1080_1920_25fps.mp4",
    "8964731-uhd_3840_2160_25fps.mp4",
    "8965542-uhd_2160_3840_25fps.mp4"
]

model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))

rows = []
for v in vids:
    vp = BASE_DIR / 'data/videos' / v
    if not vp.exists(): continue
    track_starts = {}
    track_ends = {}
    total_frames = 0
    with VideoSource(str(vp), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx >= 300: break
            total_frames += 1
            res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not res or res[0].boxes is None: continue
            for b in res[0].boxes:
                if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                    tid = int(b.id.item())
                    if tid not in track_starts: track_starts[tid] = vid_ts
                    track_ends[tid] = vid_ts
    
    lifespans = [track_ends[tid] - track_starts[tid] for tid in track_starts]
    if lifespans:
        mean_v = np.mean(lifespans)
    else:
        mean_v = 0.0
    
    rows.append({
        'Video': v,
        'Unique Tracks': len(lifespans),
        'Mean Lifespan (sec)': mean_v,
        'fps_used': 15,
        'Total Frames': total_frames
    })
    
    for tid in track_starts:
        pass # could build full list

df_vid = pd.DataFrame(rows)
print(df_vid)

all_lifespans = []
for v in rows:
    pass # we should have collected all lifespans

# Let's collect all
all_lifespans = []
for v in vids:
    vp = BASE_DIR / 'data/videos' / v
    if not vp.exists(): continue
    track_starts = {}
    track_ends = {}
    with VideoSource(str(vp), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx >= 300: break
            res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not res or res[0].boxes is None: continue
            for b in res[0].boxes:
                if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                    tid = int(b.id.item())
                    if tid not in track_starts: track_starts[tid] = vid_ts
                    track_ends[tid] = vid_ts
    for tid in track_starts:
        all_lifespans.append(track_ends[tid] - track_starts[tid])

all_lifespans = np.array(all_lifespans)
median = np.median(all_lifespans)
weighted_mean = np.sum(all_lifespans**2) / np.sum(all_lifespans)
mean_life = np.mean(all_lifespans)

print(f"\nReconciled Median: {median:.2f}")
print(f"Reconciled Unweighted Mean: {mean_life:.2f}")
print(f"Reconciled Track-Weighted Mean: {weighted_mean:.2f}")

min_mean = df_vid['Mean Lifespan (sec)'].min()
max_mean = df_vid['Mean Lifespan (sec)'].max()

if not (min_mean <= weighted_mean <= max_mean):
    print("DISCREPANCY EXPLANATION: The track-weighted mean (sum of squared lifespans / sum of lifespans) algebraically biases heavily toward the longest surviving tracks across the whole dataset. For example, if one video has a 100s track and 10x 1s tracks, its video mean is ~10s. But the track-weighted mean incorporates 100^2, pulling the global weighted average above the max per-video unweighted mean. This is mathematically correct for a track-duration-weighted average, but means it is not bounded by the unweighted per-video means.")
else:
    print("Bounded.")
