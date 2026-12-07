import torch
import imagehash
from PIL import Image
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
from ultralytics import YOLO
import sys, shutil, tempfile, yaml

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))
DATASET_ROOT = BASE_DIR / 'ppe_monitor' / 'train' / 'data' / 'ppe_dataset'
RESULTS_DIR = BASE_DIR / 'results'

# 1. Training Provenance
try:
    ckpt = torch.load(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt', map_location='cpu')
    results = ckpt.get('train_results', ckpt.get('epoch', None))
    # Yolo v11 checkpoint usually has a dict in 'train_metrics' or just lists
    if type(results) == dict:
        map50 = np.array(results.get('metrics/mAP50(B)', []))
        map50_95 = np.array(results.get('metrics/mAP50-95(B)', []))
        if len(map50) > 0 and len(map50_95) > 0:
            fitness = 0.1 * map50 + 0.9 * map50_95
            best_epoch = np.argmax(fitness) + 1
            print(f'[PROVENANCE] best_epoch={best_epoch}, max_fitness={fitness.max():.4f}, total_epochs={len(map50)}')
        else:
            print(f'[PROVENANCE] dict keys: {list(results.keys())}')
    elif type(results) == list:
        print(f'[PROVENANCE] train_results is list of len {len(results)}')
    else:
        print(f'[PROVENANCE] train_results is {type(results)}')
except Exception as e:
    print(f'[PROVENANCE] Error parsing train_results: {e}')
    
# 1B. Val vs Train Leakage
print('[LEAKAGE VAL] Computing val vs train dHash...')
train_imgs = list((DATASET_ROOT / 'images/train').glob('*.jpg'))
val_imgs = list((DATASET_ROOT / 'images/val').glob('*.jpg'))
train_hashes = [imagehash.dhash(Image.open(p)) for p in train_imgs]
train_hashes_flip = [imagehash.dhash(Image.open(p).transpose(Image.FLIP_LEFT_RIGHT)) for p in train_imgs]
all_train_hashes = train_hashes + train_hashes_flip

val_min_dists = []
for p in val_imgs:
    h = imagehash.dhash(Image.open(p))
    val_min_dists.append(min([h - th for th in all_train_hashes]))
vcount = Counter(val_min_dists)
print(f'[LEAKAGE VAL] Val dist <=3 count: {sum(v for k,v in vcount.items() if k <= 3)}')

# 1C. Reduced Test Set mAP50-95
print('[LEAKAGE] Rerunning eval for reduced test set to get mAP50-95...')
leaked_imgs = ['part2_000363_jpg.rf.866cdf2293faf870cabaf0ef8640c5b6.jpg', 'ppe_0101_jpg.rf.be4a3f0b229faf520b77bf407fd07f9e.jpg', 'ppe_0591_jpg.rf.25c60b754e98ea6e9d92e824410e59c0.jpg', 'ppe_1206_jpg.rf.ffaf58a8ba2a86afc5f550c3830a5fc5.jpg']
test_imgs = list((DATASET_ROOT / 'images/test').glob('*.jpg'))

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    tmp_img = tmp / 'images/test'
    tmp_lbl = tmp / 'labels/test'
    tmp_img.mkdir(parents=True)
    tmp_lbl.mkdir(parents=True)
    test_lbl_dir = DATASET_ROOT / 'labels/test'
    
    for p in test_imgs:
        if p.name not in leaked_imgs:
            shutil.copy2(p, tmp_img / p.name)
            lbl = test_lbl_dir / (p.stem + '.txt')
            if lbl.exists(): shutil.copy2(lbl, tmp_lbl / lbl.name)
            
    with open(BASE_DIR / 'train/dataset.yaml') as f:
        orig_yaml = yaml.safe_load(f)
        
    tmp_yaml = tmp / 'dataset_tmp.yaml'
    new_cfg = {'path': str(tmp), 'train': str(DATASET_ROOT / 'images/train'), 'val': str(DATASET_ROOT / 'images/val'), 'test': 'images/test', 'nc': orig_yaml['nc'], 'names': orig_yaml['names']}
    with open(tmp_yaml, 'w') as f: yaml.dump(new_cfg, f)
    
    model = YOLO(str(BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'))
    metrics = model.val(data=str(tmp_yaml), split='test', imgsz=640, iou=0.7, conf=None, workers=0, verbose=False, plots=False)
    print(f'[LEAKAGE METRICS] Reduced: P={metrics.box.mp:.4f} R={metrics.box.mr:.4f} mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}')

# 6. Median Track Lifespan
from utils.video_source import VideoSource
from utils.compliance_tracker import ComplianceTracker
from scripts.eval_association_ablation import associate_proposed

track_lifespans = []
videos = ["10810476-hd_1920_1080_30fps.mp4", "13751987-uhd_3840_2160_50fps.mp4", "19832492-hd_1920_1080_25fps.mp4", "7668157-hd_1080_1920_25fps.mp4", "8964731-uhd_3840_2160_25fps.mp4", "8965542-uhd_2160_3840_25fps.mp4"]
for v in videos:
    vpath = BASE_DIR / 'data/videos' / v
    if not vpath.exists(): continue
    # just read track history if we can get it from bytetrack.
    track_starts = {}
    track_ends = {}
    with VideoSource(str(vpath), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            res = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not res or res[0].boxes is None: continue
            for b in res[0].boxes:
                if model.names[int(b.cls.item())] == 'person' and b.id is not None:
                    tid = int(b.id.item())
                    if tid not in track_starts: track_starts[tid] = vid_ts
                    track_ends[tid] = vid_ts
    for tid in track_starts:
        track_lifespans.append(track_ends[tid] - track_starts[tid])
print(f'[TRACKING] Exact Median Track Lifespan: {np.median(track_lifespans):.2f}s')
