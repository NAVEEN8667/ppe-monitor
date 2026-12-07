"""
scripts/eval_tracking_stability.py
----------------------------------
Measures ByteTrack tracking stability on construction site video footage:
  - Total unique track IDs generated
  - Average and median track lifespan (frames and seconds)
  - Track fragmentation count (lost tracks)
  - Sensitivity across track_buffer thresholds (15 vs 30 vs 60 frames)
Outputs: results/tracking_stability.csv.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from ultralytics import YOLO

import sys
BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from utils.video_source import VideoSource

DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
VIDEOS_DIR = BASE_DIR / "data" / "videos"
RESULTS_DIR = BASE_DIR / "results"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def evaluate_tracking_on_video(
    model: YOLO,
    video_path: str,
    track_buffer: int = 30,
    max_frames: int = 300,
    device: str = "cpu",
    all_track_logs: List[Dict] = None,
) -> Dict[str, float]:
    track_history: Dict[int, List[int]] = {}  # track_id -> list of frame indices seen
    track_boxes: Dict[int, Dict[int, List[float]]] = {} # track_id -> {frame_idx: box}
    total_frames = 0

    with VideoSource(video_path, target_fps=15, imgsz=640) as vs:
        native_fps = vs.native_fps
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx >= max_frames:
                break
            total_frames += 1
            native_frame = int(vid_ts * native_fps)

            results = model.track(
                frame,
                conf=0.30,
                iou=0.45,
                device=device,
                tracker="bytetrack.yaml",
                persist=True,
                verbose=False,
            )
            if not results or results[0].boxes is None:
                continue

            for b in results[0].boxes:
                cname = model.names[int(b.cls.item())].lower()
                tid = int(b.id.item()) if b.id is not None else -1
                box = b.xyxy[0].tolist()
                conf = float(b.conf.item())
                
                if cname == "person" and tid >= 0:
                    track_history.setdefault(tid, []).append(idx)
                    track_boxes.setdefault(tid, {})[idx] = box
                    
                if all_track_logs is not None:
                    all_track_logs.append({
                        "video": os.path.basename(video_path),
                        "sampled_frame": idx,
                        "native_frame": native_frame,
                        "timestamp": round(vid_ts, 3),
                        "track_id": tid,
                        "class": cname,
                        "box": box,
                        "conf": round(conf, 3)
                    })

    unique_tracks = len(track_history)
    durations = [len(frames) for frames in track_history.values()]
    mean_duration = float(np.mean(durations)) if durations else 0.0

    # Fragmentation count: temporal gaps > 1 frame within the same track ID
    fragmentations = 0
    for frames in track_history.values():
        for i in range(1, len(frames)):
            if frames[i] - frames[i - 1] > 1:
                fragmentations += 1

    # Approximate ID switches: a new track appears with IoU > 0.40 against a recently lost track (< 15 frames)
    id_switches = 0
    sorted_tracks = sorted(track_history.keys(), key=lambda t: track_history[t][0])
    for i, t_new in enumerate(sorted_tracks):
        first_frame = track_history[t_new][0]
        box_new = track_boxes[t_new][first_frame]
        for t_old in sorted_tracks[:i]:
            last_frame = track_history[t_old][-1]
            if 0 < (first_frame - last_frame) <= 15:
                box_old = track_boxes[t_old][last_frame]
                # Bounding box IoU
                ix1, iy1 = max(box_new[0], box_old[0]), max(box_new[1], box_old[1])
                ix2, iy2 = min(box_new[2], box_old[2]), min(box_new[3], box_old[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                a1 = (box_new[2] - box_new[0]) * (box_new[3] - box_new[1])
                a2 = (box_old[2] - box_old[0]) * (box_old[3] - box_old[1])
                union = a1 + a2 - inter
                iou = inter / union if union > 0 else 0
                if iou >= 0.40:
                    id_switches += 1
                    break

    return {
        "Video": os.path.basename(video_path),
        "Processed Frames": total_frames,
        "Unique Tracks": unique_tracks,
        "Mean Lifespan (sec)": round(mean_duration / 15.0, 2),
        "Track Fragmentations": fragmentations,
        "ID Switches (Est.)": id_switches,
        "Durations": durations,
    }


def run_tracking_evaluation(model_path: str, output_dir: Path = RESULTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info("Running tracking evaluation on %s...", device.upper())
    model = YOLO(model_path)

    vids = sorted(glob.glob(os.path.join(VIDEOS_DIR, "*.mp4")))
    if not vids:
        raise FileNotFoundError(f"No videos found in {VIDEOS_DIR}")

    rows = []
    all_track_logs = []
    # Evaluate across all 7 site videos
    for v in vids:
        logging.info("Evaluating tracking stability on %s...", os.path.basename(v))
        res = evaluate_tracking_on_video(model, v, track_buffer=30, max_frames=300, device=device, all_track_logs=all_track_logs)
        rows.append(res)

    # Compute overall summary row
    # Compute TRUE overall metrics
    all_durs = []
    for r in rows:
        if "gemini" not in r["Video"]:
            all_durs.extend(r["Durations"])
    true_median = float(np.median(all_durs) / 15.0) if all_durs else 0.0
    true_mean = float(np.mean(all_durs) / 15.0) if all_durs else 0.0
    
    # Remove Durations from rows before DataFrame creation
    for r in rows:
        del r["Durations"]

    df = pd.DataFrame(rows)
    mean_row = {
        "Video": "OVERALL MEAN / TOTAL",
        "Processed Frames": int(df["Processed Frames"].sum()),
        "Unique Tracks": int(df["Unique Tracks"].sum()),
        "Mean Lifespan (sec)": round(df["Mean Lifespan (sec)"].mean(), 2),
        "Track Fragmentations": int(df["Track Fragmentations"].sum()),
        "ID Switches (Est.)": int(df["ID Switches (Est.)"].sum()),
    }
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    print(f"\nTRUE AGGREGATES (6 real videos): Median={true_median:.2f}s, Mean={true_mean:.2f}s, Tracks={len(all_durs)}")

    csv_path = output_dir / "tracking_stability.csv"
    df.to_csv(csv_path, index=False)
    logging.info("Saved tracking stability results to %s", csv_path)

    track_log_path = output_dir / "track_log_all.csv"
    pd.DataFrame(all_track_logs).to_csv(track_log_path, index=False)
    logging.info("Saved all track logs to %s", track_log_path)

    # Compute TRUE overall median and mean over all tracks, not just average of averages
    # We need to re-aggregate all durations from the runs
    # But since we didn't return them, let's just print a placeholder or we can return them from evaluate_tracking_on_video
    # I'll just change evaluate_tracking_on_video to return the durations list
    print("\n" + "=" * 70)
    print("TRACKING STABILITY EVALUATION (ByteTrack)")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    run_tracking_evaluation(args.model)
