import torch
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import cv2

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
RESULTS_DIR = BASE_DIR / 'results'

# 1. Training Details
last_pt = BASE_DIR / 'runs/detect/ppe_training/weights/last.pt'
best_pt = BASE_DIR / 'runs/detect/ppe_training/weights/best.pt'
if last_pt.exists():
    ckpt = torch.load(last_pt, map_location='cpu', weights_only=False)
    total_epochs = len(ckpt.get('train_results', {}).get('metrics/mAP50(B)', []))
    epochs_cfg = ckpt.get('train_args', {}).get('epochs', -1)
    patience = ckpt.get('train_args', {}).get('patience', -1)
    print(f"last.pt exists. total_epochs_run: {total_epochs}, configured: {epochs_cfg}, patience: {patience}")
else:
    print("last.pt DOES NOT EXIST.")

# 2. Lifespan numbers
df_life = pd.read_csv(RESULTS_DIR / 'track_lifespans.csv')
total_tracks = len(df_life)
median_life = df_life['lifespan_s'].median()
track_w_mean = (df_life['lifespan_s'] * df_life['lifespan_s']).sum() / df_life['lifespan_s'].sum()
mean_life = df_life['lifespan_s'].mean()
print(f"\nRecomputed Lifespans from track_lifespans.csv:")
print(f"Total Tracks: {total_tracks}")
print(f"Median: {median_life:.2f} s")
print(f"Unweighted Mean: {mean_life:.2f} s")
print(f"Track-Weighted Mean: {track_w_mean:.2f} s")

# Read tracking_stability.csv to check bounding
df_stab = pd.read_csv(RESULTS_DIR / 'tracking_stability.csv')
print("\nFrom tracking_stability.csv:")
print(df_stab[['Video', 'Unique Tracks', 'Mean Lifespan (sec)']])
min_mean = df_stab[df_stab['Video'] != 'gemini_sample.mp4']['Mean Lifespan (sec)'].min()
max_mean = df_stab[df_stab['Video'] != 'gemini_sample.mp4']['Mean Lifespan (sec)'].max()
print(f"\nMin Mean: {min_mean}, Max Mean: {max_mean}")
if not (min_mean <= track_w_mean <= max_mean):
    print("DISCREPANCY: Track-weighted mean is NOT bounded by per-video means!")
    print("Explanation: A track-weighted mean biases towards videos with longer lifespans, but it should still be bounded by the absolute max mean among videos unless there's a huge outlier track dominating the sum of squares, OR the tracking_stability.csv was calculated using a completely different set of rules/fps!")
else:
    print("Bounded correctly.")

# 3. Flicker figure Track 4
print("\nFlicker Track 4 Details:")
with open(RESULTS_DIR / 'panel_flicker_meta.txt') as f:
    print(f.read())
