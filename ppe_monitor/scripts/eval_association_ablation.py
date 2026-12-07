import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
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
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


def associate_nearest(persons, ppes, max_dist=300):
    """Nearest-box Euclidean distance baseline."""
    workers = [{"box": p["box"], "helmet": None, "vest": None, "goggles": None} for p in persons]
    for ppe in ppes:
        k = ppe["ppe_key"]
        if k not in ["helmet", "vest", "goggles", "no_helmet"]:
            continue
        item_key = "helmet" if k in ["helmet", "no_helmet"] else k
        pbox = ppe["box"]
        pcx, pcy = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2

        best_d = float("inf")
        best_w = -1
        for w_idx, w in enumerate(workers):
            wb = w["box"]
            wcx, wcy = (wb[0] + wb[2]) / 2, (wb[1] + wb[3]) / 2
            d = ((pcx - wcx) ** 2 + (pcy - wcy) ** 2) ** 0.5
            if d < best_d and d <= max_dist:
                best_d = d
                best_w = w_idx

        if best_w >= 0:
            workers[best_w][item_key] = (k != "no_helmet")
    return workers


def associate_containment_only(persons, ppes):
    """Containment-only bipartite matching (no anatomical zones or cranial padding)."""
    workers = [{"box": p["box"], "helmet": None, "vest": None, "goggles": None} for p in persons]
    by_item = {}
    for p in ppes:
        k = p["ppe_key"]
        if k not in ["helmet", "vest", "goggles", "no_helmet"]:
            continue
        item_key = "helmet" if k in ["helmet", "no_helmet"] else k
        by_item.setdefault(item_key, []).append(p)

    for item_key, item_list in by_item.items():
        if not persons or not item_list:
            continue
        n_p, n_g = len(persons), len(item_list)
        cost = np.ones((n_p, n_g), dtype=float)

        for pi, p in enumerate(persons):
            pbox = p["box"]
            for gi, g in enumerate(item_list):
                gbox = g["box"]
                # Containment fraction: intersection / ppe_area
                ix1, iy1 = max(pbox[0], gbox[0]), max(pbox[1], gbox[1])
                ix2, iy2 = min(pbox[2], gbox[2]), min(pbox[3], gbox[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                garea = (gbox[2] - gbox[0]) * (gbox[3] - gbox[1])
                containment = inter / (garea + 1e-6)
                if containment >= 0.20:
                    cost[pi, gi] = 1.0 - containment

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 0.80:
                g = item_list[c]
                workers[r][item_key] = (g["ppe_key"] != "no_helmet")

    return workers


def evaluate_association():
    gt_file = DATA_DIR / "gt_association.json"
    if not gt_file.exists():
        logging.error("Ground truth file missing: %s", gt_file)
        sys.exit(1)

    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    model = YOLO(str(DEFAULT_MODEL))

    methods = [
        ("Nearest-Box Proximity", "nearest"),
        ("Containment-Only Bipartite", "containment"),
        ("Proposed Hungarian + Zone Prior", "proposed"),
    ]

    table_rows = []

    for method_name, method_key in methods:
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
            if not ret:
                continue

            results = model.predict(frame, conf=0.30, iou=0.45, verbose=False)[0]
            boxes = results.boxes.xyxy.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()

            persons = []
            ppes = []
            for b, cls_id in zip(boxes, classes):
                name = model.names[int(cls_id)].lower()
                if name == "person":
                    persons.append({"box": b.tolist(), "conf": 0.8})
                elif name in ["helmet", "vest", "goggles", "no-helmet"]:
                    ppes.append({
                        "ppe_key": name.replace("-", "_"),
                        "box": b.tolist(),
                        "conf": 0.8,
                    })

            if method_key == "nearest":
                workers = associate_nearest(persons, ppes, max_dist=frame.shape[1] * 0.3)
            elif method_key == "containment":
                workers = associate_containment_only(persons, ppes)
            else:
                workers = associate_hungarian(
                    persons, ppes,
                    min_score=0.25, pad_top=0.10, min_height=40,
                )

            for gt_worker in record["workers"]:
                if gt_worker["occluded"]:
                    continue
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
                pred_h = pred_w.get("helmet") is True
                pred_v = pred_w.get("vest") is True

                # Helmet check
                if gt_h and pred_h:
                    tp += 1
                elif gt_h and not pred_h:
                    fn += 1
                elif not gt_h and pred_h:
                    fp += 1
                    misattributions += 1

                # Vest check
                if gt_v and pred_v:
                    tp += 1
                elif gt_v and not pred_v:
                    fn += 1
                elif not gt_v and pred_v:
                    fp += 1
                    misattributions += 1

        precision = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0
        recall = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        table_rows.append({
            "Method": method_name,
            "Total Workers": total_workers,
            "Assignment Precision (%)": round(precision, 2),
            "Assignment Recall (%)": round(recall, 2),
            "F1-Score (%)": round(f1, 2),
            "Cross-Worker Misattributions": misattributions,
        })

    df = pd.DataFrame(table_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = RESULTS_DIR / "association_ablation.csv"
    df.to_csv(csv_out, index=False)
    logging.info("Association accuracy saved to %s", csv_out)

    print("\n" + "=" * 80)
    print("TABLE II: ASSOCIATION ACCURACY AGAINST GROUND TRUTH (ALL METHODS)")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    evaluate_association()
