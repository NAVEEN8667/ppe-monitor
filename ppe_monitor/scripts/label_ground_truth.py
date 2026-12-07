"""
scripts/label_ground_truth.py
-----------------------------
Interactive tool to create ground truth annotations for:
  1. PPE-to-Worker Association: Samples frames, displays workers, and prompts
     the user to tag true PPE status (Helmet, Vest, Goggles, Occlusion).
     Saves to: data/gt_association.json
  2. Temporal Violation Intervals: Interactive video playback to record
     ground truth violation intervals (track_id, item, start_ts, end_ts).
     Saves to: data/gt_violations.json

Usage:
  # Association ground truth labeling
  python scripts/label_ground_truth.py --mode association --num-frames 20

  # Temporal violation interval labeling
  python scripts/label_ground_truth.py --mode violations --video data/videos/site.mp4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent.parent.resolve()
DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
DATA_DIR = BASE_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def label_association(model_path: str, video_path: str = "", num_frames: int = 15, out_file: Path = DATA_DIR / "gt_association.json"):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gt_records: List[Dict[str, Any]] = []
    if out_file.exists():
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                gt_records = json.load(f)
            logging.info("Loaded %d existing association frames from %s", len(gt_records), out_file)
        except Exception:
            gt_records = []

    model = YOLO(model_path)
    if video_path and os.path.exists(video_path):
        target_video = video_path
    else:
        video_files = list(VIDEOS_DIR.glob("*.mp4"))
        if not video_files:
            logging.error("No videos found in %s", VIDEOS_DIR)
            return
        target_video = str(video_files[0])
    cap = cv2.VideoCapture(target_video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    step = max(total_frames // (num_frames + 2), 1)
    frame_indices = [i * step for i in range(1, num_frames + 1)]

    print("\n" + "=" * 65)
    print("INTERACTIVE ASSOCIATION GROUND TRUTH LABELER")
    print("=" * 65)
    print("Instructions:")
    print("  - For each worker detected in the frame, answer: y (yes) or n (no)")
    print("  - Type 'skip' to skip frame, or 'quit' to save and exit.\n")

    for f_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        ts_sec = round(f_idx / fps, 2)
        res = model.predict(frame, conf=0.30, iou=0.45, verbose=False)[0]

        # Filter person boxes
        persons = []
        for b in res.boxes:
            cname = model.names[int(b.cls.item())].lower()
            if cname == "person":
                persons.append(b.xyxy[0].tolist())

        if not persons:
            continue

        # Draw frame with labeled worker numbers
        disp_frame = frame.copy()
        for idx, box in enumerate(persons, start=1):
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(disp_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(disp_frame, f"Worker #{idx}", (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Save annotated image for convenient offline/IDE viewing
        frame_dir = DATA_DIR / "labeling_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frame_img_path = frame_dir / f"frame_{f_idx}.jpg"
        cv2.imwrite(str(frame_img_path), disp_frame)

        try:
            cv2.imshow("Ground Truth Frame (Press any key in terminal)", disp_frame)
            cv2.waitKey(100)
        except Exception:
            pass

        print(f"\n--- Frame {f_idx} (Timestamp: {ts_sec}s) — {len(persons)} Workers Detected ---")
        print(f"    [Frame image saved to: {frame_img_path}]")
        cmd = input("Label this frame? [y/skip/quit]: ").strip().lower()
        if cmd == "quit":
            break
        if cmd == "skip":
            continue

        frame_record: Dict[str, Any] = {
            "video": os.path.basename(target_video),
            "frame_idx": f_idx,
            "timestamp": ts_sec,
            "workers": [],
        }

        for w_idx, box in enumerate(persons, start=1):
            print(f"  Worker #{w_idx}:")
            h = input("    Wearing Helmet? [y/n]: ").strip().lower() == "y"
            v = input("    Wearing Vest? [y/n]: ").strip().lower() == "y"
            g = input("    Wearing Goggles? [y/n]: ").strip().lower() == "y"
            occ = input("    Severely Occluded / Too Small? [y/n]: ").strip().lower() == "y"

            frame_record["workers"].append({
                "worker_id": w_idx,
                "box": box,
                "helmet": h,
                "vest": v,
                "goggles": g,
                "occluded": occ,
            })

        gt_records.append(frame_record)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(gt_records, f, indent=2)
        print(f"  Saved annotation! Total frames annotated: {len(gt_records)}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nGround truth successfully saved to: {out_file}\n")


def label_violations(video_path: str, out_file: Path = DATA_DIR / "gt_violations.json"):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    if out_file.exists():
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                records = json.load(f)
            logging.info("Loaded %d existing violation intervals from %s", len(records), out_file)
        except Exception:
            records = []

    print("\n" + "=" * 65)
    print("TEMPORAL VIOLATION INTERVAL GROUND TRUTH LABELER")
    print("=" * 65)
    print(f"Target Video: {video_path}")
    print("Enter ground truth violation segments observed during video playback.")
    print("Format: worker_id, item (helmet/vest/goggles), start_sec, end_sec\n")

    while True:
        entry = input("Add violation interval? (e.g. '1, helmet, 4.5, 12.0' or 'quit'): ").strip()
        if entry.lower() == "quit":
            break
        parts = [p.strip() for p in entry.split(",")]
        if len(parts) != 4:
            print("Invalid format. Please supply: worker_id, item, start_sec, end_sec")
            continue
        try:
            wid = int(parts[0])
            item = parts[1].lower()
            start_t = float(parts[2])
            end_t = float(parts[3])
            records.append({
                "video": os.path.basename(video_path),
                "track_id": wid,
                "item": item,
                "start_seconds": start_t,
                "end_seconds": end_t,
            })
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            print(f"  Added interval: Worker {wid} missing {item} from {start_t}s to {end_t}s.")
        except Exception as e:
            print(f"Error parsing entry: {e}")

    print(f"\nGround truth violations saved to: {out_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["association", "violations"], default="association")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--video", default="")
    parser.add_argument("--num-frames", type=int, default=15)
    args = parser.parse_args()

    if args.mode == "association":
        label_association(args.model, video_path=args.video, num_frames=args.num_frames)
    else:
        v_path = args.video
        if not v_path:
            vids = list(VIDEOS_DIR.glob("*.mp4"))
            if vids:
                v_path = str(vids[0])
            else:
                raise FileNotFoundError("No video files found.")
        label_violations(v_path)
