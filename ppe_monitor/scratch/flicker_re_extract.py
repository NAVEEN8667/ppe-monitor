from pathlib import Path
import sys
import cv2
from ultralytics import YOLO
import pandas as pd

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
from utils.video_source import VideoSource
from scripts.eval_association_ablation import associate_proposed
from utils.compliance_tracker import ComplianceTracker

model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))
vpath = BASE_DIR / 'data/videos/10810476-hd_1920_1080_30fps.mp4'

track_hist = {'ts': [], 'raw': [], 'frames': [], 'boxes': [], 'confs': []}

print("Processing video for Track 331...")
with VideoSource(str(vpath), target_fps=15, imgsz=640) as vs:
    for idx, (frame, vid_ts) in enumerate(vs):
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
            tid = w.get('id') or w.get('track_id') # handle both just in case
            if tid == 331:
                if w.get('occluded'): raw = 'unknown'
                elif w.get('helmet') is False: raw = 'violation'
                elif w.get('helmet') is True: raw = 'ok'
                else: raw = 'unknown'
                
                track_hist['ts'].append(vid_ts)
                track_hist['raw'].append(raw)
                track_hist['frames'].append((idx, frame.copy()))
                track_hist['boxes'].append(w['box'])
                
        if idx % 100 == 0:
            print(f"Frame {idx}")

print("Len track_hist:", len(track_hist['raw']))

ok_viol = 0
ok_unk = 0
toggle_indices = []

raw = track_hist['raw']
for i in range(1, len(raw)):
    if raw[i] != raw[i-1]:
        if (raw[i] == 'ok' and raw[i-1] == 'violation') or (raw[i] == 'violation' and raw[i-1] == 'ok'):
            ok_viol += 1
        elif (raw[i] == 'ok' and raw[i-1] == 'unknown') or (raw[i] == 'unknown' and raw[i-1] == 'ok'):
            ok_unk += 1
        toggle_indices.append(i)

flicker_dir = BASE_DIR / 'results/flicker_frames'
flicker_dir.mkdir(exist_ok=True)
saved_frames = []

for i in toggle_indices[:4]: # Save up to 4 frames
    f_idx, frame = track_hist['frames'][i]
    ts = track_hist['ts'][i]
    box = track_hist['boxes'][i]
    out = flicker_dir / f'track331_frame{f_idx}.jpg'
    cv2.imwrite(str(out), frame)
    saved_frames.append(f"Frame {f_idx} (Timestamp: {ts:.2f}s) - Box: {box}")

with open(BASE_DIR / 'results/flicker_stats.txt', 'w') as f:
    f.write(f"ok<->violation toggles: {ok_viol}\n")
    f.write(f"ok<->unknown toggles: {ok_unk}\n")
    for s in saved_frames:
        f.write(s + "\n")
