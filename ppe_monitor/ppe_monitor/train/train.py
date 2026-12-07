"""
train.py
---------
YOLOv11 Training Script for PPE Detection.

Trains a YOLOv11 model to detect Helmet, Safety-Vest, Gloves, and Goggles
on construction site images, starting from a pretrained COCO backbone for
optimal transfer learning.

Usage:
    # Quick training (nano model, good for testing)
    python train/train.py

    # Full training (small model, better accuracy)
    python train/train.py --model yolo11s.pt --epochs 100 --batch 16

    # Resume from a previous run
    python train/train.py --resume

Output:
    runs/detect/ppe_training/weights/
        best.pt    ← use this for inference
        last.pt    ← last epoch checkpoint
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR    = Path(__file__).parent.parent          # ppe_monitor/
DATASET_YAML = BASE_DIR / "train" / "dataset.yaml"
RUNS_DIR    = BASE_DIR / "runs"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the training script."""
    parser = argparse.ArgumentParser(
        description="Train a YOLOv11 model for PPE detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", default="yolo11n.pt",
        choices=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"],
        help=(
            "YOLOv11 backbone size. "
            "n=nano (fastest), s=small, m=medium, l=large, x=xlarge (most accurate). "
            "Recommended: yolo11s.pt for a good speed/accuracy balance."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs. 50 is a good starting point.",
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size. Reduce to 8 or 4 if you get CUDA out-of-memory errors.",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Input image size (pixels, square). 640 is the YOLO standard.",
    )
    parser.add_argument(
        "--device", default="",
        help="Compute device: '' for auto-detect, '0' for GPU 0, 'cpu' for CPU-only.",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Number of DataLoader workers. Set to 0 on Windows if you see errors.",
    )
    parser.add_argument(
        "--project", default=str(RUNS_DIR / "detect"),
        help="Root directory for saving training runs.",
    )
    parser.add_argument(
        "--name", default="ppe_training",
        help="Name of this training run (sub-directory under --project).",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from the last checkpoint (last.pt) of this run.",
    )
    parser.add_argument(
        "--patience", type=int, default=20,
        help="Early stopping patience (epochs without mAP improvement).",
    )
    parser.add_argument(
        "--lr0", type=float, default=0.01,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--augment", action="store_true", default=True,
        help="Enable Mosaic / MixUp / Albumentations augmentation.",
    )
    return parser


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_environment() -> None:
    """Check that required packages and dataset are available."""
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        log.error(
            "ultralytics not installed.  Run:  pip install ultralytics"
        )
        sys.exit(1)

    if not DATASET_YAML.exists():
        log.error(
            "dataset.yaml not found at %s.\n"
            "Run prepare_dataset.py first, or update the path manually.",
            DATASET_YAML,
        )
        sys.exit(1)

    log.info("Environment OK.")
    log.info("Dataset YAML : %s", DATASET_YAML)


def _check_gpu() -> None:
    """Log GPU availability information."""
    try:
        import torch  # noqa: F401
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
            log.info("GPU detected : %s (%.1f GB VRAM)", gpu_name, vram_gb)
        else:
            log.warning(
                "No CUDA GPU detected — training will run on CPU. "
                "This may take several hours. Consider using Google Colab with a T4 GPU."
            )
    except ImportError:
        log.warning("torch not found separately — ultralytics will handle device selection.")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> Path:
    """
    Run YOLOv11 training with the given arguments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Path to the best model weights file (best.pt).
    """
    from ultralytics import YOLO

    _check_gpu()

    if args.resume:
        # Resume from last checkpoint of the same run
        last_ckpt = Path(args.project) / args.name / "weights" / "last.pt"
        if not last_ckpt.exists():
            log.error("Cannot resume — checkpoint not found: %s", last_ckpt)
            sys.exit(1)
        log.info("Resuming training from: %s", last_ckpt)
        model = YOLO(str(last_ckpt))
    else:
        log.info("Loading backbone: %s", args.model)
        model = YOLO(args.model)

    log.info("=" * 60)
    log.info("Starting PPE YOLOv11 Training")
    log.info("  Model    : %s", args.model)
    log.info("  Epochs   : %d", args.epochs)
    log.info("  Batch    : %d", args.batch)
    log.info("  Image sz : %d", args.imgsz)
    log.info("  Dataset  : %s", DATASET_YAML)
    log.info("=" * 60)

    results = model.train(
        data      = str(DATASET_YAML),
        epochs    = args.epochs,
        batch     = args.batch,
        imgsz     = args.imgsz,
        device    = args.device if args.device else None,
        workers   = args.workers,
        project   = args.project,
        name      = args.name,
        patience  = args.patience,
        lr0       = args.lr0,
        augment   = args.augment,
        val       = True,       # run validation after each epoch
        save      = True,       # save best and last checkpoints
        plots     = True,       # generate confusion matrix, PR curve, etc.
        verbose   = True,
        resume    = args.resume,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"

    log.info("=" * 60)
    log.info("Training complete!")
    log.info("Best weights saved to: %s", best_weights)
    log.info("=" * 60)

    # Run validation on the best model
    log.info("Running final validation with best.pt ...")
    val_model   = YOLO(str(best_weights))
    val_results = val_model.val(data=str(DATASET_YAML))

    log.info(
        "Validation mAP@50: %.4f  |  mAP@50-95: %.4f",
        val_results.box.map50,
        val_results.box.map,
    )

    _print_next_steps(best_weights)
    return best_weights


def _print_next_steps(best_weights: Path) -> None:
    """Print instructions for integrating the trained model."""
    rel_path = os.path.relpath(best_weights, BASE_DIR)
    log.info("")
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  Next Step — Integrate into PPE Monitor              ║")
    log.info("╠══════════════════════════════════════════════════════╣")
    log.info("║  In ppe_monitor/app.py, inside create_app():         ║")
    log.info("║                                                       ║")
    log.info("║  from utils.yolo_backend import YOLOv11Backend       ║")
    log.info("║  app.detector = PPEDetector(                         ║")
    log.info("║      backend=YOLOv11Backend(r'%s')", rel_path)
    log.info("║  )                                                    ║")
    log.info("╚══════════════════════════════════════════════════════╝")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()
    _validate_environment()
    train(args)


if __name__ == "__main__":
    main()
