import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd
from ultralytics import YOLO
import cv2

BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from utils.hungarian_assoc import associate_hungarian

DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0: return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

def evaluate_association():
    gt_file = DATA_DIR / "gt_association.json"
    if not gt_file.exists():
        logging.error("Ground truth file missing: %s", gt_file)
        sys.exit(1)
        
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
        
    model = YOLO(str(DEFAULT_MODEL))
    
    tp, fp, fn = 0, 0, 0
    misattributions = 0
    total_workers = 0
    
    for record in gt_data:
        vid_name = record["video"]
        f_idx = record["frame_idx"]
        
        cap = cv2.VideoCapture(str(DATA_DIR / "videos" / vid_name))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret: continue
        
        results = model.predict(frame, conf=0.30, iou=0.45, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        
        persons = []
        ppes = []
        for b, cls_id in zip(boxes, classes):
            name = model.names[int(cls_id)].lower()
            if name == 'person':
                persons.append({"box": b.tolist(), "conf": 0.8})
            elif name in ['helmet', 'vest', 'goggles', 'no-helmet']:
                ppes.append({
                    'ppe_key': name.replace('-', '_'),
                    'box': b.tolist(),
                    'conf': 0.8
                })
                
        # Use our hungarian association method
        workers = associate_hungarian(persons, ppes)
        
        for gt_worker in record["workers"]:
            if gt_worker["occluded"]: continue
            total_workers += 1
            gt_box = gt_worker["box"]
            gt_h = gt_worker["helmet"]
            gt_v = gt_worker["vest"]
            
            best_iou = 0
            best_w_idx = -1
            for p_idx, p_dict in enumerate(persons):
                score = iou(gt_box, p_dict["box"])
                if score > best_iou:
                    best_iou = score
                    best_w_idx = p_idx
                    
            if best_iou < 0.5 or best_w_idx == -1:
                fn += (1 if gt_h else 0) + (1 if gt_v else 0)
                continue
                
            pred_w = workers[best_w_idx]
            pred_h = pred_w.get("helmet") == True
            pred_v = pred_w.get("vest") == True
            
            # Helmet check
            if gt_h and pred_h: tp += 1
            elif gt_h and not pred_h: fn += 1
            elif not gt_h and pred_h:
                fp += 1
                misattributions += 1
                
            # Vest check
            if gt_v and pred_v: tp += 1
            elif gt_v and not pred_v: fn += 1
            elif not gt_v and pred_v:
                fp += 1
                misattributions += 1
                
    precision = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0
    recall = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    rows = [{
        "Method": "Proposed Hungarian + Zone Prior",
        "Total Workers": total_workers,
        "Assignment Precision (%)": round(precision, 2),
        "Assignment Recall (%)": round(recall, 2),
        "F1-Score (%)": round(f1, 2),
        "Cross-Worker Misattributions": misattributions
    }]
    
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = RESULTS_DIR / "association_ablation.csv"
    df.to_csv(csv_out, index=False)
    logging.info("Association accuracy saved to %s", csv_out)
    
    print("\n" + "=" * 70)
    print("TABLE II: ASSOCIATION ACCURACY AGAINST GROUND TRUTH")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)

if __name__ == "__main__":
    evaluate_association()
