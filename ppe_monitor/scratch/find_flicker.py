import pandas as pd
import numpy as np
from collections import defaultdict
import json
import ast
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.hungarian_assoc import associate_hungarian
from utils.compliance_tracker import ComplianceTracker

df = pd.read_csv("results/track_log_all.csv")
df = df[df['video'] != "gemini_generated_video_e024c872.mp4"]

# Group by video, then frame
def find_flicker():
    best_toggles = -1
    best_info = {}

    for video, v_df in df.groupby("video"):
        # group by frame
        frames = sorted(v_df['sampled_frame'].unique())
        
        # We need to simulate the pipeline
        # For each frame, we need person_boxes and ppe_items
        
        # Track history per worker for this video
        # We'll run the association and compliance tracker
        
        track_raw_status = defaultdict(dict) # tid -> {frame_idx: status}
        track_deb_status = defaultdict(dict) # tid -> {frame_idx: status}
        
        def on_open(evt):
            pass
        def on_close(evt):
            pass
            
        tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5, on_open=on_open, on_close=on_close)
        
        for f_idx in frames:
            f_df = v_df[v_df['sampled_frame'] == f_idx]
            ts = f_df['timestamp'].iloc[0]
            
            persons = []
            ppes = []
            for _, row in f_df.iterrows():
                box = ast.literal_eval(row['box'])
                conf = row['conf']
                cname = row['class']
                if cname == 'person':
                    persons.append({'box': box, 'conf': conf, 'track_id': row['track_id']})
                else:
                    ppes.append({'box': box, 'conf': conf, 'ppe_key': cname.replace('-', '_')})
                    
            workers = associate_hungarian(persons, ppes, min_score=0.25, pad_top=0.10, min_height=40)
            
            # update compliance tracker
            for w in workers:
                tid = w.get("track_id", -1)
                if tid < 0: continue
                occluded = w.get("occluded", False)
                val = w.get('helmet')
                
                if occluded or val is None:
                    status = "unknown"
                elif val:
                    status = "ok"
                else:
                    status = "violation"
                    
                track_raw_status[tid][f_idx] = status
                tracker.update(tid, 'helmet', status, ts, dt=1.0/15.0) # approx dt
                
                is_viol = tracker.is_violating(tid, 'helmet')
                track_deb_status[tid][f_idx] = 'violation' if is_viol else 'ok'
                
        # Now analyze toggles for each track
        for tid, statuses in track_raw_status.items():
            f_indices = sorted(statuses.keys())
            if not f_indices: continue
            
            # Find 2s windows (30 frames at 15fps)
            for i, start_f in enumerate(f_indices):
                window_frames = [f for f in f_indices if start_f <= f <= start_f + 30]
                
                toggles = 0
                ok_unknown = 0
                prev = None
                for f in window_frames:
                    st = statuses[f]
                    if prev is not None:
                        if (prev == 'ok' and st == 'violation') or (prev == 'violation' and st == 'ok'):
                            toggles += 1
                        elif (prev == 'ok' and st == 'unknown') or (prev == 'unknown' and st == 'ok'):
                            ok_unknown += 1
                    prev = st
                    
                if toggles > best_toggles:
                    best_toggles = toggles
                    # Calculate stats
                    t_df = v_df[(v_df['track_id'] == tid) & (v_df['class'] == 'person')]
                    areas = []
                    confs = []
                    for _, r in t_df.iterrows():
                        bx = ast.literal_eval(r['box'])
                        areas.append((bx[2]-bx[0]) * (bx[3]-bx[1]))
                        confs.append(r['conf'])
                        
                    first_f = f_indices[0]
                    last_f = f_indices[-1]
                    lifetime_span = last_f - first_f + 1
                    absent = lifetime_span - len(f_indices)
                    
                    # debounced changes overall
                    deb_changes = 0
                    prev_deb = None
                    for f in f_indices:
                        dst = track_deb_status[tid][f]
                        if prev_deb is not None and dst != prev_deb:
                            deb_changes += 1
                        prev_deb = dst
                        
                    best_info = {
                        "video": video,
                        "track_id": int(tid),
                        "toggles (ok<->violation) in 2s": int(toggles),
                        "ok<->unknown in 2s": int(ok_unknown),
                        "debounced changes": int(deb_changes),
                        "frames present": int(len(f_indices)),
                        "absent frames": int(absent),
                        "mean box size": float(np.mean(areas)),
                        "mean conf": float(np.mean(confs))
                    }

    print(json.dumps(best_info, indent=2))

if __name__ == "__main__":
    find_flicker()
