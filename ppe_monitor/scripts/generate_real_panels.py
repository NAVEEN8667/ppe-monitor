"""
scripts/generate_real_panels.py
-------------------------------
Generates qualitative panels and plots from REAL video logs, avoiding synthetic drawings.
"""

from __future__ import annotations

import os
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

import sys
BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))

from utils.video_source import VideoSource
from utils.compliance_tracker import ComplianceTracker
from scripts.eval_association_ablation import associate_proposed

DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
TEST_VIDEO = BASE_DIR / "data" / "videos" / "10810476-hd_1920_1080_30fps.mp4"
RESULTS_DIR = BASE_DIR / "results"

def generate_panels():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(DEFAULT_MODEL))
    tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5)

    track_history = {}
    
    success_frame_saved = False
    failure_frame_saved = False
    
    print(f"Processing {TEST_VIDEO.name} for real qualitative examples...")
    
    last_ts = 0.0
    with VideoSource(str(TEST_VIDEO), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            dt = vid_ts - last_ts if idx > 0 else 1/15.0
            last_ts = vid_ts
            if idx > 450: # process 30 seconds
                break
                
            results = model.track(
                frame, conf=0.30, iou=0.45, device="cuda", 
                tracker="bytetrack.yaml", persist=True, verbose=False
            )
            
            if not results or results[0].boxes is None:
                continue
                
            res = results[0]
            person_boxes = []
            ppe_dets = []
            
            for b in res.boxes:
                cname = model.names[int(b.cls.item())].lower()
                conf = float(b.conf.item())
                xyxy = b.xyxy[0].tolist()
                
                if cname == "person" and b.id is not None:
                    tid = int(b.id.item())
                    person_boxes.append({"box": xyxy, "conf": conf, "track_id": tid})
                elif cname in ["helmet", "vest", "goggles", "no-helmet"]:
                    ppe_key = cname.replace("-", "_")
                    ppe_dets.append({"box": xyxy, "conf": conf, "ppe_key": ppe_key})
                    
            workers = associate_proposed(person_boxes, ppe_dets, positive_only=False)
            
            # Save raw and debounced status for plotting
            for w in workers:
                tid = w.get("track_id")
                if tid is None: continue
                
                # Raw status
                if w.get("occluded"):
                    raw_status = "unknown"
                elif w.get("helmet") is False:
                    raw_status = "violation"
                elif w.get("helmet") is True:
                    raw_status = "ok"
                else:
                    raw_status = "unknown"
                    
                tracker.update(tid, "helmet", raw_status, vid_ts, dt)
                
                # Retrieve internal state
                item_state = tracker._states.get(tid, {}).get("helmet")
                debounced_val = 1
                if item_state and item_state.state.value == "violating":
                    debounced_val = 0
                
                track_history.setdefault(tid, {"ts": [], "raw": [], "debounced": []})
                
                raw_val = 1 if raw_status == "ok" else 0
                track_history[tid]["ts"].append(vid_ts)
                track_history[tid]["raw"].append(raw_val)
                track_history[tid]["debounced"].append(debounced_val)
                
            # Heuristic for Success Panel (Crowded scene)
            if not success_frame_saved and len(workers) >= 4:
                annotated = res.plot()
                cv2.imwrite(str(RESULTS_DIR / "panel_success.png"), annotated)
                with open(RESULTS_DIR / "panel_success_meta.txt", "w") as f:
                    f.write(f"Video: {TEST_VIDEO.name}\nFrame Index: {idx}\nTimestamp: {vid_ts:.2f}s\n")
                success_frame_saved = True
                
            # Heuristic for Failure Panel (Scale / Low Conf)
            if not failure_frame_saved:
                for w in workers:
                    x1, y1, x2, y2 = w["box"]
                    w_h = y2 - y1
                    if w_h < 60: # Very small worker
                        annotated = res.plot()
                        cv2.imwrite(str(RESULTS_DIR / "panel_failure_cases.png"), annotated)
                        with open(RESULTS_DIR / "panel_failure_meta.txt", "w") as f:
                            f.write(f"Video: {TEST_VIDEO.name}\nFrame Index: {idx}\nTimestamp: {vid_ts:.2f}s\nCase: Low scale (height < 60px)\n")
                        failure_frame_saved = True
                        break

    # Find a track with flicker (raw status changes but debounced doesn't, or debounced smooths it)
    flicker_found = False
    for tid, data in track_history.items():
        raw = data["raw"]
        deb = data["debounced"]
        transitions = sum(1 for i in range(1, len(raw)) if raw[i] != raw[i-1])
        if transitions >= 2 and len(raw) > 30:
            plt.figure(figsize=(10, 4))
            plt.step(data["ts"], raw, where="post", label="Raw Status (1=OK, 0=Viol)", linestyle="--", alpha=0.7)
            plt.step(data["ts"], deb, where="post", label="Debounced Status", linewidth=2)
            plt.xlabel("Time (s)")
            plt.ylabel("Helmet Compliance Status")
            plt.title(f"Flicker Suppression (Track ID {tid}, Video: {TEST_VIDEO.name})")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(str(RESULTS_DIR / "panel_flicker_suppression.png"), dpi=300)
            plt.close()
            with open(RESULTS_DIR / "panel_flicker_meta.txt", "w") as f:
                f.write(f"Video: {TEST_VIDEO.name}\nTrack ID: {tid}\n")
            flicker_found = True
            break
            
    if not flicker_found:
        print("No real flicker example found in the processed video segment. Did not generate flicker plot.")
    if not success_frame_saved:
        print("No real crowded success example found.")
    if not failure_frame_saved:
        print("No real failure/small-scale example found.")
        
    print("Done.")

if __name__ == "__main__":
    generate_panels()
