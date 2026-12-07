import sys
from pathlib import Path
BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
from utils.video_source import VideoSource
from ultralytics import YOLO

vpath = BASE_DIR / 'data/videos/10810476-hd_1920_1080_30fps.mp4'
model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))

boxes = []
confs = []

with VideoSource(str(vpath), target_fps=15, imgsz=640) as vs:
    for idx, (frame, vid_ts) in enumerate(vs):
        res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
        if not res or res[0].boxes is None: continue
        for b in res[0].boxes:
            if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                tid = int(b.id.item())
                if tid == 4:
                    boxes.append(b.xyxy[0].tolist())
                    confs.append(float(b.conf.item()))
                    
if boxes:
    mean_w = sum([b[2]-b[0] for b in boxes])/len(boxes)
    mean_h = sum([b[3]-b[1] for b in boxes])/len(boxes)
    mean_conf = sum(confs)/len(confs)
    print(f"Track 4 - Frames: {len(boxes)}, Mean Box: {mean_w:.1f}x{mean_h:.1f}, Mean Conf: {mean_conf:.3f}")
else:
    print("Track 4 not found.")
