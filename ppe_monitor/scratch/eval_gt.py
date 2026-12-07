import json
import numpy as np
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
import sys
sys.path.insert(0, str(BASE_DIR))
from utils.detector import PPEDetector, PPEDetectionConfig
import cv2

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

def eval_association():
    gt_file = BASE_DIR / "data" / "gt_association.json"
    if not gt_file.exists():
        print("GT not found.")
        return
        
    with open(gt_file, "r") as f:
        gt_data = json.load(f)
        
    cfg = PPEDetectionConfig()
    cfg.model_path = str(BASE_DIR / "runs/detect/ppe_training/weights/best.pt")
    detector = PPEDetector(cfg)
    
    tp, fp, fn = 0, 0, 0
    misattributions = 0
    
    for record in gt_data:
        vid_name = record["video"]
        f_idx = record["frame_idx"]
        
        cap = cv2.VideoCapture(str(BASE_DIR / "data/videos" / vid_name))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret: continue
        
        results = detector.model.predict(frame, conf=0.30, iou=0.45, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        
        # Simulate proposed assignment (Hungarian)
        # It's easier to just call detector.detect_and_bind which handles everything
        from utils.hungarian_assoc import associate_ppe_to_workers
        persons = []
        ppes = []
        for b, cls_id in zip(boxes, classes):
            name = detector.model.names[int(cls_id)].lower()
            if name == 'person':
                persons.append(b.tolist())
            elif name in ['helmet', 'vest', 'goggles', 'no-helmet']:
                ppes.append({
                    'class': name,
                    'box': b.tolist(),
                    'conf': 0.8
                })
        
        assigned_items, _ = associate_ppe_to_workers(persons, ppes, image_height=frame.shape[0])
        
        # Evaluate against GT
        for gt_worker in record["workers"]:
            if gt_worker["occluded"]: continue
            gt_box = gt_worker["box"]
            gt_h = gt_worker["helmet"]
            gt_v = gt_worker["vest"]
            
            # Find matching predicted worker
            best_iou = 0
            best_w_idx = -1
            for p_idx, p_box in enumerate(persons):
                score = iou(gt_box, p_box)
                if score > best_iou:
                    best_iou = score
                    best_w_idx = p_idx
                    
            if best_iou < 0.5 or best_w_idx == -1:
                # Missed worker detection
                fn += (1 if gt_h else 0) + (1 if gt_v else 0)
                continue
                
            pred_items = assigned_items[best_w_idx]
            pred_h = any(i['class'] == 'helmet' for i in pred_items)
            pred_v = any(i['class'] == 'vest' for i in pred_items)
            
            # Accuracy check for helmet
            if gt_h and pred_h: tp += 1
            elif gt_h and not pred_h: fn += 1
            elif not gt_h and pred_h:
                fp += 1
                # Is it a misattribution? (if another worker was supposed to get it)
                misattributions += 1
                
            # Accuracy check for vest
            if gt_v and pred_v: tp += 1
            elif gt_v and not pred_v: fn += 1
            elif not gt_v and pred_v:
                fp += 1
                misattributions += 1
                
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"Evaluated {len(gt_data)} frames.")
    print(f"Assignment Precision: {precision:.4f}")
    print(f"Assignment Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Cross-Worker Misattributions: {misattributions}")

if __name__ == "__main__":
    eval_association()
