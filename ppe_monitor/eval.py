"""
eval.py
-------
Standalone CLI script to evaluate the YOLOv11 model on the validation dataset.

Calculates mAP, precision, and recall.
Outputs:
  - Markdown report (reports/evaluation_report.md)
  - CSV confusion matrix (reports/confusion_matrix.csv)

Usage:
    .venv\\Scripts\\python.exe eval.py [--model PATH] [--data PATH]
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent.resolve()
DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = BASE_DIR / "yolo11s.pt"

DEFAULT_DATA = BASE_DIR / "train" / "dataset.yaml"
REPORTS_DIR  = BASE_DIR / "reports"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_evaluation(model_path: str, data_path: str) -> None:
    if not os.path.exists(model_path):
        logging.error("Model not found: %s", model_path)
        return
    if not os.path.exists(data_path):
        logging.error("Dataset YAML not found: %s", data_path)
        return

    logging.info("Loading model: %s", model_path)
    model = YOLO(model_path)

    logging.info("Starting evaluation on %s", data_path)
    # Run validation
    metrics = model.val(data=data_path, split="val", plots=True, verbose=False)

    # Prepare outputs
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path  = REPORTS_DIR / "evaluation_report.md"
    csv_path = REPORTS_DIR / "confusion_matrix.csv"

    # Extract overall metrics
    map50_95 = metrics.box.map    # mAP@0.5:0.95
    map50    = metrics.box.map50  # mAP@0.5
    mp       = metrics.box.mp     # Mean Precision
    mr       = metrics.box.mr     # Mean Recall

    # Extract per-class metrics
    # metrics.box.class_result is a tuple: (class_indices, precision, recall, map50, map)
    # if it doesn't exist or changed, fallback to parsing names
    class_names = model.names
    per_class_results = []
    
    if hasattr(metrics.box, 'ap_class_index'):
        for i, c_idx in enumerate(metrics.box.ap_class_index):
            name = class_names[c_idx]
            p = metrics.box.p[i]
            r = metrics.box.r[i]
            ap50 = metrics.box.ap50[i]
            ap = metrics.box.ap[i]
            per_class_results.append({
                "Class": name, "Precision": f"{p:.4f}", "Recall": f"{r:.4f}",
                "mAP@50": f"{ap50:.4f}", "mAP@50-95": f"{ap:.4f}"
            })
    else:
        logging.warning("Could not extract per-class metrics directly.")

    # 1. Markdown Report
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# YOLOv11 PPE Model Evaluation Report\n\n")
        f.write(f"- **Model**: `{model_path}`\n")
        f.write(f"- **Dataset**: `{data_path}`\n\n")
        
        f.write("## Overall Metrics\n\n")
        f.write("| Metric | Value |\n|---|---|\n")
        f.write(f"| Mean Precision | {mp:.4f} |\n")
        f.write(f"| Mean Recall | {mr:.4f} |\n")
        f.write(f"| mAP @ 0.5 | {map50:.4f} |\n")
        f.write(f"| mAP @ 0.5:0.95 | {map50_95:.4f} |\n\n")
        
        if per_class_results:
            f.write("## Per-Class Metrics\n\n")
            f.write(pd.DataFrame(per_class_results).to_markdown(index=False))
            f.write("\n\n")
            
        f.write("## Confusion Matrix & Plots\n")
        f.write("Plots such as the confusion matrix, PR curves, and F1 curves have been saved to the YOLO runs directory (e.g. `runs/detect/val`).\n")

    logging.info("Markdown report saved to: %s", md_path)

    # 2. Confusion Matrix CSV
    # Ultralytics calculates confusion matrix and stores it in metrics.confusion_matrix
    if hasattr(metrics, "confusion_matrix"):
        matrix = metrics.confusion_matrix.matrix
        # Matrix is [N_classes + 1 (background), N_classes + 1]
        # Rows = Ground Truth, Cols = Predicted
        labels = [class_names[i] for i in range(len(class_names))] + ["background"]
        
        # Ensure shapes match
        if matrix.shape[0] == len(labels):
            df_cm = pd.DataFrame(matrix, index=labels, columns=labels)
            df_cm.index.name = "True"
            df_cm.to_csv(csv_path)
            logging.info("Confusion matrix CSV saved to: %s", csv_path)
        else:
            logging.warning("Confusion matrix shape mismatch. Matrix: %s, Labels: %s", matrix.shape, len(labels))
    else:
        logging.warning("Confusion matrix not found in metrics object.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLOv11 PPE model.")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to weights file (.pt)")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to dataset.yaml")
    
    args = parser.parse_args()
    run_evaluation(args.model, args.data)
