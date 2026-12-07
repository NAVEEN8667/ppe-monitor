"""
scripts/eval_test_set.py
------------------------
Evaluates the trained YOLOv11 model on the held-out TEST split (171 images).
Extracts overall and per-class metrics (P, R, mAP@50, mAP@50-95) and the test
confusion matrix. Outputs clean CSV and Markdown reports to results/.
"""

import argparse
import logging
import os
import shutil
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent.parent.resolve()
DEFAULT_MODEL = BASE_DIR / "runs" / "detect" / "ppe_training" / "weights" / "best.pt"
DEFAULT_DATA = BASE_DIR / "train" / "dataset.yaml"
RESULTS_DIR = BASE_DIR / "results"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_test_evaluation(model_path: str, data_path: str, output_dir: Path = RESULTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    logging.info("Loading model: %s", model_path)
    model = YOLO(model_path)

    run_name = "test_eval_final"
    save_dir = BASE_DIR / "runs" / "detect" / run_name

    logging.info("Running evaluation on held-out TEST split...")
    metrics = model.val(
        data=data_path,
        split="test",
        plots=True,
        verbose=True,
        project=str(BASE_DIR / "runs" / "detect"),
        name=run_name,
        exist_ok=True,
    )

    class_names = model.names
    overall_p = float(metrics.box.mp)
    overall_r = float(metrics.box.mr)
    overall_map50 = float(metrics.box.map50)
    overall_map50_95 = float(metrics.box.map)

    # Per-class metrics
    per_class = []
    if hasattr(metrics.box, "ap_class_index"):
        for i, c_idx in enumerate(metrics.box.ap_class_index):
            c_name = class_names[c_idx]
            p = float(metrics.box.p[i])
            r = float(metrics.box.r[i])
            map50 = float(metrics.box.ap50[i])
            map50_95 = float(metrics.box.ap[i])
            per_class.append({
                "Class": c_name,
                "Precision": round(p, 4),
                "Recall": round(r, 4),
                "mAP@50": round(map50, 4),
                "mAP@50-95": round(map50_95, 4),
            })

    # Overall row
    per_class.append({
        "Class": "ALL (Overall)",
        "Precision": round(overall_p, 4),
        "Recall": round(overall_r, 4),
        "mAP@50": round(overall_map50, 4),
        "mAP@50-95": round(overall_map50_95, 4),
    })

    df_metrics = pd.DataFrame(per_class)
    metrics_csv = output_dir / "test_metrics.csv"
    df_metrics.to_csv(metrics_csv, index=False)
    logging.info("Saved test metrics to %s", metrics_csv)

    # Markdown summary
    md_path = output_dir / "test_evaluation_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# YOLOv11 Held-Out Test Set Evaluation Report\n\n")
        f.write(f"- **Model**: `{model_path}`\n")
        f.write(f"- **Dataset**: `{data_path}` (split: `test`)\n\n")
        f.write("## Performance Metrics\n\n")
        f.write(df_metrics.to_markdown(index=False))
        f.write("\n\n")

    # Confusion matrix
    if hasattr(metrics, "confusion_matrix"):
        matrix = metrics.confusion_matrix.matrix
        labels = [class_names[i] for i in range(len(class_names))] + ["background"]
        if matrix.shape[0] == len(labels):
            df_cm = pd.DataFrame(matrix, index=labels, columns=labels)
            df_cm.index.name = "True"
            cm_csv = output_dir / "test_confusion_matrix.csv"
            df_cm.to_csv(cm_csv)
            logging.info("Saved test confusion matrix to %s", cm_csv)

    # Copy plots from run folder to results/
    for img_name in ["BoxPR_curve.png", "BoxF1_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png"]:
        src_img = save_dir / img_name
        if src_img.exists():
            shutil.copy2(src_img, output_dir / f"test_{img_name}")
            logging.info("Copied plot %s to results/", img_name)

    print("\n" + "=" * 60)
    print("HELD-OUT TEST SET EVALUATION COMPLETE")
    print("=" * 60)
    print(df_metrics.to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on held-out test set.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to weights file.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to dataset.yaml.")
    args = parser.parse_args()
    run_test_evaluation(args.model, args.data)
