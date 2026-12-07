# Traceability Matrix: Claims vs. Empirical Evidence

Every claim made in the manuscript is tied directly to a verifiable repository artifact, configuration file, or evaluated metric table.

| # | Manuscript Claim | Supporting Artifact in Repo | Exact Value or Mechanism | Status |
|---|---|---|---|---|
| **C1** | **Multi-Class PPE Detection Backbone** | `scratch/extract_final_metrics.py`<br>`results/dhash_histogram.csv` | YOLOv11s architecture. Held-out test set (171 imgs): P=0.9173, R=0.8657, mAP50=0.9224, mAP50-95=0.5953. Reduced (167 imgs): P=0.9170, R=0.8643, mAP50=0.9229, mAP50-95=0.5951. | SUPPORTED |
| **C2** | **Persistent Worker Tracking (ByteTrack)** | `results/tracking_stability.csv`<br>`scripts/eval_tracking_stability.py` | Settings: conf=0.30, iou=0.45, bytetrack.yaml, target_fps=15, imgsz=640, max 300 frames. 6 real videos: 49 tracks, mean lifespan 1.08s, median 0.47s. 10810476-hd: 29 tracks, 25 frags, 3 ID switches. 7668157-hd: 7 tracks, 11 frags. | SUPPORTED |
| **C3** | **Constrained Bipartite Assignment** | `utils/hungarian_assoc.py`<br>`scripts/eval_association_ablation.py` | Hungarian assignment with anatomical body-zone priors. Code uses `scipy.optimize.linear_sum_assignment` on negated score matrix (maximisation). O(K^3). | SUPPORTED (code logic) |
| **C4** | **Temporal Debouncing (Hysteresis)** | `utils/compliance_tracker.py`<br>`scripts/eval_debounce_ablation.py` | Dual-threshold state machine: COMPLIANT→ONSET→VIOLATING→CLEARING. Unknown frames ignored (do not advance timers). PENDING_CLEAR + violation → reverts to VIOLATING. | SUPPORTED (code logic) |
| **C5** | **Dataset Split & Leakage Audit** | `scratch/extract_final_metrics.py`<br>`results/dhash_histogram.csv` | 1,698 total images (1,358 train / 169 val / 171 test). 4 test images with dHash dist ≤ 3; 6 val images with dist ≤ 3. No systematic leakage detected. | SUPPORTED |
| **C6** | **Decision Policy Trade-Off** | `scripts/eval_association_ablation.py` | Descriptive comparison of Policy A (absence = violation). Policy A goggles required = 8.05%, not required = 38.03%. | SUPPORTED (descriptive only) |
| **C7** | **Inference Latency** | `results/latency_breakdown.csv` | Benchmarked on NVIDIA GeForce RTX 3050 6GB Laptop GPU. Detection: 15.69 ms/frame GPU. End-to-end: 129.1 ms CPU total. Different machine from training. | SUPPORTED |

## Pending / Gaps

| Item | Status |
|---|---|
| Table II (Association Accuracy) | **[TODO]** — requires human-labelled `gt_association.json` (current file has only 4 frames) |
| Table III (Debounce Sweep) | **[TODO]** — requires human-labelled `gt_violations.json` (current file is pseudo-GT from pipeline) |
| Training hardware | UNCONFIRMED — "AWS EC2 g4dn.xlarge, T4 GPU" removed from main.tex; author must re-add if accurate |
| Video sources and licences | **[TODO]** — author must state provenance |
| References [2]-[5],[7] | SUSPECT — title/venue/pages not verified against DOIs |
| YOLO11 / CHVG dataset refs | **[TODO]** — missing from references.bib |
