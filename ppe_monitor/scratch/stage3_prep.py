import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import cv2

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# 1. Training provenance
ckpt = torch.load(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt', map_location='cpu', weights_only=False)
results = ckpt.get('train_results', {})
args = ckpt.get('train_args', {})

epochs_configured = args.get('epochs', 'unknown')
patience = args.get('patience', 'unknown')

if 'metrics/mAP50(B)' in results:
    map50 = np.array(results['metrics/mAP50(B)'])
    map50_95 = np.array(results['metrics/mAP50-95(B)'])
    total_epochs_run = len(map50)
    fitness = 0.1 * map50 + 0.9 * map50_95
    best_epoch = int(np.argmax(fitness)) + 1
else:
    total_epochs_run = 'unknown'
    best_epoch = 'unknown'

with open(RESULTS_DIR / 'checkpoint_metadata.txt', 'w') as f:
    f.write(f"Configured epochs: {epochs_configured}\n")
    f.write(f"Patience: {patience}\n")
    f.write(f"Total epochs run: {total_epochs_run}\n")
    f.write(f"Best epoch (argmax fitness): {best_epoch}\n")

# 2. Flicker figure frames & toggles (Track 331 in 10810476-hd_1920_1080_30fps.mp4)
from ultralytics import YOLO
from utils.video_source import VideoSource
from utils.compliance_tracker import ComplianceTracker
from scripts.eval_association_ablation import associate_proposed

model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))
vpath = BASE_DIR / 'data/videos/10810476-hd_1920_1080_30fps.mp4'
tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5)

track_hist = {'ts': [], 'raw': [], 'deb': [], 'frames': [], 'boxes': [], 'confs': []}
last_ts = 0.0

print("Processing video for flicker frames...")
with VideoSource(str(vpath), target_fps=15, imgsz=640) as vs:
    for idx, (frame, vid_ts) in enumerate(vs):
        dt = vid_ts - last_ts if idx > 0 else 1/15.0
        last_ts = vid_ts
        if idx > 450: break
        
        res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
        if not res or res[0].boxes is None: continue
        
        person_boxes = []
        ppe_dets = []
        for b in res[0].boxes:
            cname = model.names[int(b.cls.item())].lower()
            xyxy = b.xyxy[0].tolist()
            conf = float(b.conf.item())
            if cname == 'person' and b.id is not None:
                person_boxes.append({'box': xyxy, 'conf': conf, 'track_id': int(b.id.item())})
            elif cname in ['helmet', 'vest', 'goggles', 'no-helmet']:
                ppe_dets.append({'box': xyxy, 'conf': conf, 'ppe_key': cname.replace('-', '_')})
                
        workers = associate_proposed(person_boxes, ppe_dets, positive_only=False)
        for w in workers:
            tid = w.get('track_id')
            if tid == 331:
                if w.get('occluded'): raw_status = 'unknown'
                elif w.get('helmet') is False: raw_status = 'violation'
                elif w.get('helmet') is True: raw_status = 'ok'
                else: raw_status = 'unknown'
                
                tracker.update(tid, 'helmet', raw_status, vid_ts, dt)
                item_state = tracker._states.get(tid, {}).get('helmet')
                deb_status = 'violating' if (item_state and item_state.state.value == 'violating') else 'ok'
                
                track_hist['ts'].append(vid_ts)
                track_hist['raw'].append(raw_status)
                track_hist['deb'].append(deb_status)
                track_hist['frames'].append((idx, frame.copy()))
                track_hist['boxes'].append(w['box'])

# Analyze toggles
ok_viol = 0
ok_unk = 0
deb_changes = 0
toggle_indices = []

raw = track_hist['raw']
deb = track_hist['deb']
for i in range(1, len(raw)):
    if raw[i] != raw[i-1]:
        if (raw[i] == 'ok' and raw[i-1] == 'violation') or (raw[i] == 'violation' and raw[i-1] == 'ok'):
            ok_viol += 1
        elif (raw[i] == 'ok' and raw[i-1] == 'unknown') or (raw[i] == 'unknown' and raw[i-1] == 'ok'):
            ok_unk += 1
        toggle_indices.append(i)
    if deb[i] != deb[i-1]:
        deb_changes += 1

flicker_dir = RESULTS_DIR / 'flicker_frames'
flicker_dir.mkdir(exist_ok=True)
saved_frames = []

for i in toggle_indices[:4]: # Save 4 frames
    f_idx, frame = track_hist['frames'][i]
    ts = track_hist['ts'][i]
    box = track_hist['boxes'][i]
    out = flicker_dir / f'track331_frame{f_idx}.jpg'
    cv2.imwrite(str(out), frame)
    saved_frames.append(f"Frame {f_idx} (Timestamp: {ts:.2f}s) - Box: {box}")

with open(RESULTS_DIR / 'flicker_stats.txt', 'w') as f:
    f.write(f"ok<->violation toggles: {ok_viol}\n")
    f.write(f"ok<->unknown toggles: {ok_unk}\n")
    f.write(f"debounced changes: {deb_changes}\n")
    for s in saved_frames:
        f.write(s + "\n")

# 5. Median lifespan
videos = [
    "10810476-hd_1920_1080_30fps.mp4",
    "13751987-uhd_3840_2160_50fps.mp4",
    "19832492-hd_1920_1080_25fps.mp4",
    "7668157-hd_1080_1920_25fps.mp4",
    "8964731-uhd_3840_2160_25fps.mp4",
    "8965542-uhd_2160_3840_25fps.mp4"
]

track_lifespans = []
for v in videos:
    vp = BASE_DIR / 'data/videos' / v
    if not vp.exists(): continue
    track_starts = {}
    track_ends = {}
    with VideoSource(str(vp), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not res or res[0].boxes is None: continue
            for b in res[0].boxes:
                if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                    tid = int(b.id.item())
                    if tid not in track_starts: track_starts[tid] = vid_ts
                    track_ends[tid] = vid_ts
    for tid in track_starts:
        track_lifespans.append({'video': v, 'track_id': tid, 'lifespan_s': track_ends[tid] - track_starts[tid]})

df_life = pd.DataFrame(track_lifespans)
df_life.to_csv(RESULTS_DIR / 'track_lifespans.csv', index=False)
median_life = df_life['lifespan_s'].median()
mean_life = (df_life['lifespan_s'] * df_life['lifespan_s']).sum() / df_life['lifespan_s'].sum() # track-weighted mean
with open(RESULTS_DIR / 'lifespan_stats.txt', 'w') as f:
    f.write(f"Median: {median_life:.2f}\n")
    f.write(f"Track-weighted mean: {mean_life:.2f}\n")
