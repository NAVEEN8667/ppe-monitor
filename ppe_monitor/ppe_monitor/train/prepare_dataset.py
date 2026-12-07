"""
prepare_dataset.py
-------------------
Dataset preparation script for the PPE Monitor YOLOv11 training pipeline.

This script supports two workflows:
  1. Roboflow download  — downloads a public PPE dataset automatically.
  2. Local dataset      — validates and splits a pre-existing labelled dataset.

Usage:
    # Workflow 1: Download from Roboflow (requires a free API key)
    python train/prepare_dataset.py --source roboflow --api-key YOUR_KEY

    # Workflow 2: Use your own labelled images
    python train/prepare_dataset.py --source local --images path/to/images --labels path/to/labels

Output:
    data/ppe_dataset/
        images/train/  images/val/  images/test/
        labels/train/  labels/val/  labels/test/
"""

import os
import sys
import shutil
import random
import argparse
import logging
from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR   = Path(__file__).parent.parent          # ppe_monitor/
DATA_DIR   = BASE_DIR / "data" / "ppe_dataset"
SPLITS     = {"train": 0.80, "val": 0.10, "test": 0.10}
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Class names — must match dataset.yaml
PPE_CLASSES = ["helmet", "safety-vest", "gloves", "goggles"]

# Roboflow public PPE dataset details (Construction Site Safety dataset)
ROBOFLOW_WORKSPACE = "roboflow-universe-projects"
ROBOFLOW_PROJECT   = "construction-site-safety"
ROBOFLOW_VERSION   = 30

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
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dirs(base: Path) -> None:
    """Create the train/val/test image and label directories."""
    for split in SPLITS:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels"  / split).mkdir(parents=True, exist_ok=True)
    log.info("Directory structure created at: %s", base)


def _collect_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Collect (image_path, label_path) pairs where both files exist.

    Args:
        images_dir: Directory containing image files.
        labels_dir: Directory containing YOLO .txt label files.

    Returns:
        Sorted list of (image, label) Path tuples.
    """
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        label_path = labels_dir / (img_path.stem + ".txt")
        if label_path.exists():
            pairs.append((img_path, label_path))
        else:
            log.warning("No label found for %s — skipping.", img_path.name)
    return pairs


def _split_pairs(
    pairs: List[Tuple[Path, Path]],
    seed: int = 42,
) -> dict:
    """
    Randomly split image/label pairs into train / val / test subsets.

    Args:
        pairs: List of (image, label) tuples.
        seed:  Random seed for reproducibility.

    Returns:
        Dict mapping split name to list of pairs.
    """
    random.seed(seed)
    shuffled = list(pairs)
    random.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * SPLITS["train"])
    n_val   = int(n * SPLITS["val"])

    return {
        "train": shuffled[:n_train],
        "val":   shuffled[n_train: n_train + n_val],
        "test":  shuffled[n_train + n_val:],
    }


def _copy_split(split_name: str, pairs: List[Tuple[Path, Path]], dest: Path) -> None:
    """Copy image/label pairs into the appropriate split directory."""
    img_dest = dest / "images" / split_name
    lbl_dest = dest / "labels"  / split_name

    for img_path, lbl_path in pairs:
        shutil.copy2(img_path, img_dest / img_path.name)
        shutil.copy2(lbl_path, lbl_dest / lbl_path.name)

    log.info("  [%s] %d image/label pairs copied.", split_name, len(pairs))


def _validate_labels(labels_dir: Path) -> bool:
    """
    Validate that YOLO label files use class indices within the expected range.

    Args:
        labels_dir: Directory containing .txt label files.

    Returns:
        True if all labels are valid, False if any errors are found.
    """
    max_class = len(PPE_CLASSES) - 1
    errors = 0
    for lbl_file in labels_dir.rglob("*.txt"):
        with open(lbl_file, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    log.error("%s line %d: expected 5 values, got %d", lbl_file.name, line_no, len(parts))
                    errors += 1
                    continue
                cls_idx = int(parts[0])
                if cls_idx < 0 or cls_idx > max_class:
                    log.error(
                        "%s line %d: class index %d out of range [0, %d]",
                        lbl_file.name, line_no, cls_idx, max_class,
                    )
                    errors += 1
    if errors:
        log.error("Label validation failed with %d error(s).", errors)
        return False
    log.info("Label validation passed.")
    return True


def _print_summary(dest: Path) -> None:
    """Print a dataset summary table."""
    log.info("=" * 50)
    log.info("Dataset Summary")
    log.info("=" * 50)
    for split in ("train", "val", "test"):
        n_img = len(list((dest / "images" / split).glob("*")))
        n_lbl = len(list((dest / "labels"  / split).glob("*.txt")))
        log.info("  %-6s  images: %4d  labels: %4d", split, n_img, n_lbl)
    log.info("=" * 50)
    log.info("dataset.yaml path: %s", BASE_DIR / "train" / "dataset.yaml")
    log.info("Ready to train!  Run:  python train/train.py")


# ---------------------------------------------------------------------------
# Workflow 1 — Roboflow Download
# ---------------------------------------------------------------------------

def download_from_roboflow(api_key: str) -> None:
    """
    Download the Construction Site Safety dataset from Roboflow Universe.

    Args:
        api_key: Your Roboflow API key (free account at roboflow.com).

    Raises:
        ImportError: If the `roboflow` package is not installed.
        RuntimeError: If download fails.
    """
    try:
        from roboflow import Roboflow  # type: ignore
    except ImportError:
        log.error("roboflow package not found.  Install it with:  pip install roboflow")
        sys.exit(1)

    log.info("Connecting to Roboflow...")
    rf = Roboflow(api_key=api_key)

    log.info(
        "Downloading %s / %s v%d ...",
        ROBOFLOW_WORKSPACE, ROBOFLOW_PROJECT, ROBOFLOW_VERSION,
    )
    project  = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset  = project.version(ROBOFLOW_VERSION).download("yolov11", location=str(DATA_DIR))

    log.info("Dataset downloaded to: %s", dataset.location)
    log.info("Validating labels...")

    labels_dir = DATA_DIR / "labels"
    if labels_dir.exists():
        _validate_labels(labels_dir)

    _print_summary(DATA_DIR)


# ---------------------------------------------------------------------------
# Workflow 2 — Local Dataset
# ---------------------------------------------------------------------------

def prepare_local_dataset(images_dir: str, labels_dir: str) -> None:
    """
    Validate and split a locally labelled dataset into train/val/test.

    Args:
        images_dir: Path to the directory containing raw image files.
        labels_dir: Path to the directory containing YOLO .txt label files.
    """
    images_path = Path(images_dir).resolve()
    labels_path = Path(labels_dir).resolve()

    if not images_path.exists():
        log.error("Images directory not found: %s", images_path)
        sys.exit(1)
    if not labels_path.exists():
        log.error("Labels directory not found: %s", labels_path)
        sys.exit(1)

    log.info("Collecting image/label pairs...")
    pairs = _collect_pairs(images_path, labels_path)

    if not pairs:
        log.error("No valid image/label pairs found. Check file extensions and label names.")
        sys.exit(1)

    log.info("Found %d valid pairs.", len(pairs))

    log.info("Validating labels...")
    if not _validate_labels(labels_path):
        sys.exit(1)

    _ensure_dirs(DATA_DIR)

    log.info("Splitting into train/val/test (%.0f/%.0f/%.0f)...",
             SPLITS["train"]*100, SPLITS["val"]*100, SPLITS["test"]*100)
    split_map = _split_pairs(pairs)

    for split_name, split_pairs in split_map.items():
        _copy_split(split_name, split_pairs, DATA_DIR)

    _print_summary(DATA_DIR)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a PPE dataset for YOLOv11 training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="source", required=True)

    # Roboflow sub-command
    rf_parser = sub.add_parser("roboflow", help="Download from Roboflow Universe")
    rf_parser.add_argument(
        "--api-key", required=True,
        help="Your Roboflow API key (free at roboflow.com)",
    )

    # Local sub-command
    local_parser = sub.add_parser("local", help="Use your own labelled dataset")
    local_parser.add_argument(
        "--images", required=True,
        help="Path to directory containing raw images",
    )
    local_parser.add_argument(
        "--labels", required=True,
        help="Path to directory containing YOLO .txt label files",
    )

    return parser


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    if args.source == "roboflow":
        download_from_roboflow(args.api_key)
    elif args.source == "local":
        prepare_local_dataset(args.images, args.labels)


if __name__ == "__main__":
    main()
