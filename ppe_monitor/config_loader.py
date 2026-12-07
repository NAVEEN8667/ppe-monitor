"""
config_loader.py
----------------
Loads config.yaml and exposes a single `CFG` dict throughout the app.

Environment variable overrides:
    Any key in config.yaml can be overridden by setting an environment
    variable with the same name in UPPER_SNAKE_CASE, e.g.
        YOLO_MODEL_PATH → model_path
        CONFIDENCE      → confidence
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

_PROJECT_ROOT = Path(__file__).parent
_CONFIG_PATH  = _PROJECT_ROOT / "config.yaml"

# ---------------------------------------------------------------------------
# ENV-variable aliases  →  config key
# ---------------------------------------------------------------------------
_ENV_ALIASES: Dict[str, str] = {
    "YOLO_MODEL_PATH":        "model_path",
    "CONFIDENCE":             "confidence",
    "IOU":                    "iou",
    "DEVICE":                 "device",
    "TARGET_FPS":             "target_fps",
    "ONSET_SECONDS":          "onset_seconds",
    "CLEAR_SECONDS":          "clear_seconds",
    "TELEGRAM_COOLDOWN":      "telegram_cooldown_seconds",
    "WEBCAM_INDEX":           "webcam_index",
}


def _load() -> Dict[str, Any]:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh) or {}

    # Apply environment-variable overrides
    for env_key, cfg_key in _ENV_ALIASES.items():
        val = os.environ.get(env_key, "").strip()
        if val:
            # Try to coerce type to match existing value
            existing = cfg.get(cfg_key)
            try:
                if isinstance(existing, bool):
                    cfg[cfg_key] = val.lower() in ("1", "true", "yes")
                elif isinstance(existing, int):
                    cfg[cfg_key] = int(val)
                elif isinstance(existing, float):
                    cfg[cfg_key] = float(val)
                else:
                    cfg[cfg_key] = val
            except ValueError:
                cfg[cfg_key] = val

    # Resolve relative paths to absolute based on project root
    for path_key in ("model_path", "videos_dir", "snapshots_dir",
                     "db_path", "uploads_dir", "reports_dir"):
        raw: str = cfg.get(path_key, "")
        if raw and not os.path.isabs(raw):
            cfg[path_key] = str(_PROJECT_ROOT / raw)
        elif not raw and path_key != "model_path":
            cfg[path_key] = str(_PROJECT_ROOT / path_key.replace("_dir", "s")
                                .replace("_path", ".db"))

    return cfg


# Module-level singleton — import `CFG` everywhere
CFG: Dict[str, Any] = _load()
