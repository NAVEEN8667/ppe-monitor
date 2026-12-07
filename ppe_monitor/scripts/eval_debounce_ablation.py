"""
scripts/eval_debounce_ablation.py
---------------------------------
Ablation study on temporal debouncing (hysteresis state machine).
Sweeps onset_seconds (0.0s, 1.0s, 2.0s, 3.0s) and clear_seconds (0.5s, 1.5s, 2.5s)
across construction site video footage to evaluate:
  - Event suppression of frame flickers
  - False alarm rate per minute
  - Mean alert latency
Outputs: results/debounce_ablation.csv and results/debounce_tradeoff.png.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

import sys
BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from config_loader import CFG
from utils.compliance_tracker import ComplianceTracker, ViolationEvent
from utils.hungarian_assoc import associate_hungarian
from utils.video_source import VideoSource
from utils.yolo_backend import CLASS_TO_PPE_KEY, PERSON_CLASS_NAMES

DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
VIDEOS_DIR = BASE_DIR / "data" / "videos"
RESULTS_DIR = BASE_DIR / "results"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_video_detections(model: YOLO, video_path: str, max_frames: int = 400) -> List[Dict]:
    """Precompute frame-level worker detections to make parameter sweeps fast."""
    frame_records = []
    with VideoSource(video_path, target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx >= max_frames:
                break
            results = model.track(
                frame,
                conf=0.30,
                iou=0.45,
                device="cpu",
                tracker="bytetrack.yaml",
                persist=True,
                verbose=False,
            )
            if not results or results[0].boxes is None:
                continue

            res = results[0]
            person_boxes = []
            ppe_dets = []
            for b in res.boxes:
                cname = model.names[int(b.cls.item())].lower()
                cval = float(b.conf.item())
                xyxy = b.xyxy[0].tolist()
                tid = int(b.id.item()) if b.id is not None else -1
                if cname in PERSON_CLASS_NAMES:
                    person_boxes.append({"box": xyxy, "conf": cval, "track_id": tid})
                elif cname in CLASS_TO_PPE_KEY:
                    ppe_dets.append({"box": xyxy, "conf": cval, "ppe_key": CLASS_TO_PPE_KEY[cname]})

            workers = associate_hungarian(person_boxes, ppe_dets, min_score=0.25, pad_top=0.10, min_height=40)
            frame_records.append({"ts": vid_ts, "workers": workers})
    return frame_records


def sweep_debounce(video_records: List[Dict], output_dir: Path = RESULTS_DIR, descriptive: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_file = BASE_DIR / "data" / "gt_violations.json"
    has_gt = gt_file.exists()
    
    if not has_gt and not descriptive:
        logging.error("Ground truth file missing: %s", gt_file)
        logging.error("To run descriptive statistics only, use --descriptive flag.")
        import sys
        sys.exit(1)
    onset_values = [0.0, 1.0, 2.0, 3.0]
    clear_values = [0.5, 1.5, 2.5]

    total_duration_sec = 0.0
    if video_records:
        total_duration_sec = video_records[-1]["ts"] - video_records[0]["ts"]
    duration_min = max(total_duration_sec / 60.0, 0.01)

    results = []

    for onset in onset_values:
        for clear_s in clear_values:
            opened_events: List[ViolationEvent] = []
            closed_events: List[ViolationEvent] = []

            tracker = ComplianceTracker(
                onset_seconds=onset,
                clear_seconds=clear_s,
                on_open=opened_events.append,
                on_close=closed_events.append,
            )

            prev_ts = video_records[0]["ts"] if video_records else 0.0

            for rec in video_records:
                cur_ts = rec["ts"]
                dt = max(cur_ts - prev_ts, 0.01)
                prev_ts = cur_ts

                for w in rec["workers"]:
                    tid = w.get("track_id", -1)
                    if tid < 0:
                        continue
                    occluded = w.get("occluded", False)

                    for item in ["helmet", "vest", "goggles"]:
                        val = w.get(item)
                        if occluded or val is None:
                            status = "unknown"
                        elif val:
                            status = "ok"
                        else:
                            status = "violation"
                        tracker.update(tid, item, status, cur_ts, dt)

            n_opened = len(opened_events)
            
            # Event-level accuracy logic
            tp = 0
            fn = 0
            fp = 0
            latencies = []
            
            if has_gt:
                import json
                with open(gt_file, "r") as f: gt_data = json.load(f)
                
                # Match GT to Pred
                gt_matched = [False] * len(gt_data)
                pred_matched = [False] * len(opened_events)
                
                for gt_idx, gt in enumerate(gt_data):
                    gt_tid = gt["track_id"]
                    gt_item = gt["item"]
                    gt_start = gt["start_seconds"]
                    gt_end = gt["end_seconds"]
                    
                    match_found = False
                    for p_idx, p in enumerate(opened_events):
                        if p.track_id == gt_tid and p.item == gt_item:
                            p_start = p.timestamp
                            p_end = duration_min*60
                            for ce in closed_events:
                                if ce.track_id == p.track_id and ce.item == p.item and ce.timestamp > p.timestamp:
                                    p_end = ce.timestamp
                                    break
                            
                            if max(gt_start, p_start) <= min(gt_end, p_end):
                                match_found = True
                                pred_matched[p_idx] = True
                                latencies.append(max(0, p_start - gt_start))
                                
                    if match_found: tp += 1
                    else: fn += 1
                    
                fp = pred_matched.count(False)
                precision = pred_matched.count(True) / len(pred_matched) * 100 if len(pred_matched) > 0 else 0
                recall = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
                mean_latency = sum(latencies)/len(latencies) if latencies else 0.0
                false_alarms_per_min = fp / duration_min
                
            else:
                precision = 0.0
                recall = 0.0
                mean_latency = onset
                false_alarms_per_min = n_opened / duration_min

            results.append({
                "Onset (s)": onset,
                "Clear (s)": clear_s,
                "Total Violation Events": n_opened,
                "Precision (%)": round(precision, 1),
                "Recall (%)": round(recall, 1),
                "False Alarms/min": round(false_alarms_per_min, 2),
                "Mean Alert Latency (s)": round(mean_latency, 2),
            })

    df = pd.DataFrame(results)
    csv_path = output_dir / "debounce_ablation.csv"
    df.to_csv(csv_path, index=False)
    
    if descriptive or not has_gt:
        md_path = output_dir / "debounce_ablation.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("> **DESCRIPTIVE ONLY, NOT ACCURACY**\n\n")
            f.write(df.to_markdown(index=False))
            
    logging.info("Saved debounce ablation to %s", csv_path)

    # Plot trade-off curve
    plt.figure(figsize=(7, 4.5))
    for c in clear_values:
        sub = df[df["Clear (s)"] == c]
        plt.plot(sub["Onset (s)"], sub["Total Violation Events"], marker="o", label=f"Clear = {c}s")
    plt.title("Violation Event Frequency vs. Debounce Onset Window")
    plt.xlabel("Onset Threshold $T_{onset}$ (seconds)")
    plt.ylabel("Logged Violation Events")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plot_path = output_dir / "debounce_tradeoff.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    logging.info("Saved debounce tradeoff plot to %s", plot_path)

    print("\n" + "=" * 65)
    print("DEBOUNCE / HYSTERESIS ABLATION RESULTS")
    print("=" * 65)
    print(df.to_string(index=False))
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--video", default="")
    parser.add_argument("--descriptive", action="store_true", help="Allow descriptive output when GT is missing")
    args = parser.parse_args()

    vids = sorted(glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")))
    if not vids:
        raise FileNotFoundError(f"No test videos found in {VIDEOS_DIR}")
    target_vid = args.video if args.video else vids[0]
    logging.info("Running debounce evaluation on: %s", target_vid)

    model = YOLO(args.model)
    records = run_video_detections(model, target_vid, max_frames=350)
    sweep_debounce(records, descriptive=args.descriptive)
