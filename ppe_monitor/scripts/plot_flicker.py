import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

BASE_DIR = Path("d:/edu/finalyr/praneetha/ppe_monitor")
csv_path = BASE_DIR / "results" / "flicker_track_log.csv"

if not csv_path.exists():
    print(f"Error: {csv_path} not found.")
    sys.exit(1)

df = pd.read_csv(csv_path)

if df.empty:
    print(f"Error: {csv_path} is empty.")
    sys.exit(1)

# Map statuses to levels
# ok: 2, unknown: 1, violation: 0
status_map = {'ok': 2, 'unknown': 1, 'violation': 0, 'absent': float('nan')}
df['raw_level'] = df['raw_status'].map(status_map)
df['debounced_level'] = df['debounced_status'].map(status_map)

# Insert NaNs where there are gaps > 0.1s to break the lines
plot_ts = []
plot_raw = []
plot_deb = []
last_t = None
for i, row in df.iterrows():
    t = row['timestamp']
    r = row['raw_level']
    d = row['debounced_level']
    if last_t is not None and (t - last_t) > 0.1:
        plot_ts.append(last_t + 0.1)
        plot_raw.append(float('nan'))
        plot_deb.append(float('nan'))
    plot_ts.append(t)
    plot_raw.append(r)
    plot_deb.append(d)
    last_t = t

fig, ax = plt.subplots(figsize=(8, 3.5))

# We use where='post' for step plots
ax.step(plot_ts, [r + 0.05 if pd.notna(r) else r for r in plot_raw], where='post', label='Raw Frame Detection', color='red', linewidth=1.5, alpha=0.7)
ax.step(plot_ts, [d - 0.05 if pd.notna(d) else d for d in plot_deb], where='post', label='Debounced State', color='green', linewidth=2.5)

ax.set_ylim(-0.2, 2.3)
ax.set_yticks([0, 1, 2])
ax.set_yticklabels(['Violation', 'Unknown', 'OK'])

# Use actual time span
min_t = df['timestamp'].min()
max_t = df['timestamp'].max()
ax.set_xlim(max(0, min_t - 0.1), max_t + 0.1)

ax.set_xlabel('Time (seconds)')
ax.set_title('Track 269: Temporal Debouncing (10810476-hd)')
ax.legend(loc='lower right')
ax.grid(True, linestyle='--', alpha=0.5)

out_path = BASE_DIR / "paper" / "figures" / "panel_flicker_suppression.png"
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.tight_layout()
plt.savefig(out_path, dpi=300)
print(f"Plot saved to {out_path}")
