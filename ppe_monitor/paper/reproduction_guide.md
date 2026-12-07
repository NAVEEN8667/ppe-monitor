# Reproduction Guide: Tables and Figures

This one-page guide details the exact command-line execution and environment needed to reproduce every empirical table and figure reported in the research paper.

---

## 0. Python Environment Setup
Use the dedicated CUDA-enabled Python 3.12 virtual environment:
```powershell
# Active workspace directory:
cd D:\edu\finalyr\praneetha\ppe_monitor

# Activate / invoke GPU virtual environment:
.venv_gpu\Scripts\python.exe -c "import torch; print('CUDA Ready:', torch.cuda.is_available())"
```

---

## 1. Table I: Held-Out Test Set Metrics & Curves (Fig. 1)
- **Script:** `scripts/eval_test_set.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/eval_test_set.py --model runs/detect/ppe_training/weights/best.pt --data train/dataset.yaml
  ```
- **Outputs Generated:**
  - `results/test_metrics.csv` (Overall and per-class Precision, Recall, mAP50, mAP50-95)
  - `results/test_confusion_matrix.csv`
  - `paper/figures/test_BoxPR_curve.png` (Fig. 1 left)
  - `paper/figures/test_confusion_matrix_normalized.png` (Fig. 1 right)

---

## 2. Table II: Spatial Association & Decision Policy Ablation
- **Script:** `scripts/eval_association_ablation.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/eval_association_ablation.py --model runs/detect/ppe_training/weights/best.pt
  ```
- **Outputs Generated:**
  - `results/association_ablation.csv`
  - `results/association_ablation.md`
  - *Note:* Reports descriptive distributions across test images. Accuracy against ground truth will execute automatically once `data/gt_association.json` is populated.

---

## 3. Table III: Temporal Debouncing & Hysteresis Sweep (Fig. 3)
- **Script:** `scripts/eval_debounce_ablation.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/eval_debounce_ablation.py --model runs/detect/ppe_training/weights/best.pt --video data/videos/10810476-hd_1920_1080_30fps.mp4
  ```
- **Outputs Generated:**
  - `results/debounce_ablation.csv` (Sweep: $T_{onset} \in \{0, 1, 2, 3\}\text{s}$, $T_{clear} \in \{0.5, 1.5, 2.5\}\text{s}$)
  - `paper/figures/debounce_tradeoff.png` (Fig. 3)

---

## 4. Table IV: Pipeline Latency & Throughput Profile
- **Script:** `scripts/benchmark_latency.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/benchmark_latency.py --model runs/detect/ppe_training/weights/best.pt
  ```
- **Outputs Generated:**
  - `results/latency_breakdown.csv` (Per-stage CPU vs. RTX 3050 GPU latency)
  - `paper/figures/latency_comparison.png` (Grouped bar chart comparison)

---

## 5. Experiment 4: Multi-Video Tracking Stability (CLEAR MOT)
- **Script:** `scripts/eval_tracking_stability.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/eval_tracking_stability.py --model runs/detect/ppe_training/weights/best.pt
  ```
- **Outputs Generated:**
  - `results/tracking_stability.csv` (Evaluates all 7 site video sequences in `data/videos/`)

---

## 6. Qualitative Figures (Figs. 4, 5, 6)
- **Script:** `scripts/generate_qualitative_panels.py`
- **Command:**
  ```powershell
  .venv_gpu\Scripts\python.exe scripts/generate_qualitative_panels.py
  ```
- **Outputs Generated:**
  - `paper/figures/panel_success.png` (Fig. 4: Multi-worker Hungarian assignment with body zones)
  - `paper/figures/panel_flicker_suppression.png` (Fig. 5: Temporal hysteresis absorbing dropouts)
  - `paper/figures/panel_failure_cases.png` (challenging overlap case: no association error is claimed)
