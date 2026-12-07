import pandas as pd
import numpy as np
from collections import defaultdict
import ast
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from utils.hungarian_assoc import associate_hungarian
from utils.compliance_tracker import ComplianceTracker

df = pd.read_csv("results/track_log_all.csv")
target_video = "10810476-hd_1920_1080_30fps.mp4"
target_track = 269

v_df = df[df['video'] == target_video]
frames = sorted(v_df['sampled_frame'].unique())

def on_open(evt):
    pass
def on_close(evt):
    pass
    
tracker = ComplianceTracker(onset_seconds=2.0, clear_seconds=1.5, on_open=on_open, on_close=on_close)

out_rows = []

for f_idx in frames:
    f_df = v_df[v_df['sampled_frame'] == f_idx]
    if f_df.empty: continue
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
    
    # Check if target track is present
    target_present = any(w.get('track_id') == target_track for w in workers)
    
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
            
        tracker.update(tid, 'helmet', status, ts, dt=1.0/15.0) 
        
        if tid == target_track:
            is_viol = tracker.is_violating(tid, 'helmet')
            deb_status = 'violation' if is_viol else 'ok'
            
            out_rows.append({
                "timestamp": round(ts, 3),
                "raw_status": status,
                "debounced_status": deb_status
            })

pd.DataFrame(out_rows).to_csv("results/flicker_track_log.csv", index=False)
print("Saved flicker_track_log.csv")
