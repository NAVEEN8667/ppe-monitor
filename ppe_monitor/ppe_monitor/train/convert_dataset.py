"""
convert_dataset.py
-------------------
Converts the CHVG Pascal VOC XML dataset to YOLO format and creates the
train/val/test split required for YOLOv11 training.

Dataset source:
    train/CHVG-Dataset/CHVG-Dataset/   (jpg + xml pairs)

Original class names in this dataset:
    blue, red, white, yellow  →  helmet (worker wearing coloured hard hat)
    glass                     →  goggles
    head                      →  no-helmet  (bare head — violation marker)
    vest                      →  vest
    person                    →  person     (used for spatial grouping, not PPE)

Class mapping to 4 PPE detection classes:
    Class 0: helmet      (blue / red / white / yellow)
    Class 1: vest        (vest)
    Class 2: no-helmet   (head — bare head, for violation detection)
    Class 3: goggles     (glass)
    Class 4: person      (person — kept for worker grouping in yolo_backend.py)

Note: 'gloves' are not annotated in this dataset, so glove detection
      will not be available until you add a dataset that includes glove labels.

Output structure:
    train/data/ppe_dataset/
        images/train/  images/val/  images/test/
        labels/train/  labels/val/  labels/test/
    train/dataset.yaml   (updated automatically)

Usage:
    python train/convert_dataset.py
    python train/convert_dataset.py --split 75 15 10   # custom split ratios
"""

import os
import shutil
import random
import logging
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR    = Path(__file__).parent.parent          # ppe_monitor/
DATASET_SRC = BASE_DIR / "train" / "CHVG-Dataset" / "CHVG-Dataset"
DATASET_OUT = BASE_DIR / "train" / "data" / "ppe_dataset"
YAML_PATH   = BASE_DIR / "train" / "dataset.yaml"

# Maps original XML class names → (new_class_name, class_index)
# Classes NOT listed here are silently skipped.
CLASS_MAP: Dict[str, Tuple[str, int]] = {
    "blue":   ("helmet",    0),
    "red":    ("helmet",    0),
    "white":  ("helmet",    0),
    "yellow": ("helmet",    0),
    "vest":   ("vest",      1),
    "head":   ("no-helmet", 2),   # bare head = helmet violation
    "glass":  ("goggles",   3),
    "person": ("person",    4),
}

# Final class list for dataset.yaml (index must match CLASS_MAP values)
YOLO_CLASSES: List[str] = ["helmet", "vest", "no-helmet", "goggles", "person"]

DEFAULT_SPLIT = (0.80, 0.10, 0.10)   # train / val / test
IMG_EXTS      = {".jpg", ".jpeg", ".png", ".bmp"}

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
# XML → YOLO conversion
# ---------------------------------------------------------------------------

def _parse_xml(xml_path: Path) -> Optional[List[str]]:
    """
    Parse a single Pascal VOC XML file and return YOLO label lines.

    Args:
        xml_path: Path to the .xml annotation file.

    Returns:
        List of YOLO label strings ("cls cx cy w h"), or None if unreadable.
    """
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError as e:
        log.warning("Skipping corrupt XML %s: %s", xml_path.name, e)
        return None

    root  = tree.getroot()
    size  = root.find("size")
    if size is None:
        log.warning("No <size> tag in %s — skipping.", xml_path.name)
        return None

    img_w = float(size.findtext("width",  "0"))
    img_h = float(size.findtext("height", "0"))

    if img_w <= 0 or img_h <= 0:
        log.warning("Invalid image size in %s — skipping.", xml_path.name)
        return None

    lines: List[str] = []
    for obj in root.findall("object"):
        cls_name = (obj.findtext("name") or "").strip().lower()
        mapping  = CLASS_MAP.get(cls_name)
        if mapping is None:
            continue                        # skip unknown / irrelevant classes

        _, cls_idx = mapping
        bbox = obj.find("bndbox")
        if bbox is None:
            continue

        xmin = float(bbox.findtext("xmin", "0"))
        xmax = float(bbox.findtext("xmax", "0"))
        ymin = float(bbox.findtext("ymin", "0"))
        ymax = float(bbox.findtext("ymax", "0"))

        # Clamp to image bounds
        xmin = max(0.0, min(xmin, img_w))
        xmax = max(0.0, min(xmax, img_w))
        ymin = max(0.0, min(ymin, img_h))
        ymax = max(0.0, min(ymax, img_h))

        if xmax <= xmin or ymax <= ymin:
            continue                        # degenerate box

        # Convert to YOLO normalised format
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h
        bw = (xmax - xmin) / img_w
        bh = (ymax - ymin) / img_h

        lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    return lines  # may be empty if all objects were skipped


# ---------------------------------------------------------------------------
# Dataset Preparation
# ---------------------------------------------------------------------------

def _collect_valid_pairs(src: Path) -> List[Tuple[Path, Path]]:
    """
    Collect (image_path, xml_path) pairs where both files exist and the
    XML produces at least one valid YOLO annotation.

    Args:
        src: Directory containing interleaved .jpg and .xml files.

    Returns:
        Sorted list of valid (image, xml) Path tuples.
    """
    pairs: List[Tuple[Path, Path]] = []
    skipped = 0

    for xml_path in sorted(src.glob("*.xml")):
        stem = xml_path.stem

        # Find matching image
        img_path: Optional[Path] = None
        for ext in IMG_EXTS:
            candidate = src / (stem + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            log.debug("No image for %s — skipping.", xml_path.name)
            skipped += 1
            continue

        # Quick check that the XML yields at least one annotation
        lines = _parse_xml(xml_path)
        if lines is None or len(lines) == 0:
            log.debug("No valid annotations in %s — skipping.", xml_path.name)
            skipped += 1
            continue

        pairs.append((img_path, xml_path))

    log.info("Valid pairs: %d  |  Skipped: %d", len(pairs), skipped)
    return pairs


def _make_split(
    pairs: List[Tuple[Path, Path]],
    ratios: Tuple[float, float, float],
    seed: int = 42,
) -> Dict[str, List[Tuple[Path, Path]]]:
    """Shuffle and split pairs into train/val/test subsets."""
    random.seed(seed)
    data = list(pairs)
    random.shuffle(data)

    n       = len(data)
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])

    return {
        "train": data[:n_train],
        "val":   data[n_train: n_train + n_val],
        "test":  data[n_train + n_val:],
    }


def _write_split(
    split_name: str,
    pairs: List[Tuple[Path, Path]],
    out_base: Path,
) -> None:
    """Convert and copy all pairs for one split."""
    img_dir = out_base / "images" / split_name
    lbl_dir = out_base / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    for img_path, xml_path in pairs:
        lines = _parse_xml(xml_path)
        if not lines:
            continue

        # Copy image
        shutil.copy2(img_path, img_dir / img_path.name)

        # Write YOLO label
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        lbl_path.write_text("\n".join(lines), encoding="utf-8")
        converted += 1

    log.info("  [%-5s]  %d images written", split_name, converted)


def _write_yaml(out_base: Path) -> None:
    """Write an updated dataset.yaml pointing to the converted dataset."""
    content = f"""# YOLOv11 Dataset Configuration — CHVG PPE Dataset (auto-generated)
# Generated by: train/convert_dataset.py

# Absolute path to the dataset root
path: {out_base.as_posix()}

# Relative sub-paths
train: images/train
val:   images/val
test:  images/test

# Number of classes
nc: {len(YOLO_CLASSES)}

# Class names
# Index mapping:
#   0 helmet     — hard hat (any colour: blue / red / white / yellow)
#   1 vest       — high-visibility safety vest
#   2 no-helmet  — bare head (PPE violation marker)
#   3 goggles    — safety glasses / goggles
#   4 person     — worker body (used for spatial grouping in yolo_backend.py)
names:
{chr(10).join(f"  {i}: {n}" for i, n in enumerate(YOLO_CLASSES))}
"""
    YAML_PATH.write_text(content, encoding="utf-8")
    log.info("dataset.yaml updated at: %s", YAML_PATH)


def _print_summary(split_map: Dict[str, List], out_base: Path) -> None:
    """Print a final summary table."""
    log.info("=" * 55)
    log.info("Conversion Summary")
    log.info("=" * 55)
    for split in ("train", "val", "test"):
        n = len(list((out_base / "images" / split).glob("*.*")))
        log.info("  %-6s  %d images", split, n)
    log.info("-" * 55)
    log.info("Classes: %s", YOLO_CLASSES)
    log.info("Output:  %s", out_base)
    log.info("YAML:    %s", YAML_PATH)
    log.info("=" * 55)
    log.info("")
    log.info("Next step — run training:")
    log.info("  python train/train.py --model yolo11s.pt --epochs 100")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert CHVG VOC XML dataset to YOLO format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--src", default=str(DATASET_SRC),
        help="Path to raw dataset directory (containing .jpg + .xml files).",
    )
    p.add_argument(
        "--out", default=str(DATASET_OUT),
        help="Output directory for the converted YOLO dataset.",
    )
    p.add_argument(
        "--split", nargs=3, type=float, default=[80, 10, 10],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Split percentages (must sum to 100).",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible shuffling.",
    )
    p.add_argument(
        "--clean", action="store_true",
        help="Delete and recreate the output directory before conversion.",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args   = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)

    if not src.exists():
        log.error("Source directory not found: %s", src)
        raise SystemExit(1)

    # Validate split
    total = sum(args.split)
    if abs(total - 100) > 0.5:
        log.error("Split percentages must sum to 100, got %.1f", total)
        raise SystemExit(1)
    ratios = tuple(v / 100.0 for v in args.split)

    if args.clean and out.exists():
        log.info("Cleaning output directory: %s", out)
        shutil.rmtree(out)

    log.info("Source : %s", src)
    log.info("Output : %s", out)
    log.info("Split  : train=%.0f%%  val=%.0f%%  test=%.0f%%",
             args.split[0], args.split[1], args.split[2])
    log.info("")

    log.info("Step 1/4 — Scanning pairs...")
    pairs = _collect_valid_pairs(src)
    if not pairs:
        log.error("No valid image/annotation pairs found in: %s", src)
        raise SystemExit(1)

    log.info("Step 2/4 — Splitting data...")
    split_map = _make_split(pairs, ratios, seed=args.seed)

    log.info("Step 3/4 — Converting and writing splits...")
    for split_name, split_pairs in split_map.items():
        _write_split(split_name, split_pairs, out)

    log.info("Step 4/4 — Writing dataset.yaml...")
    _write_yaml(out)

    _print_summary(split_map, out)


if __name__ == "__main__":
    main()
