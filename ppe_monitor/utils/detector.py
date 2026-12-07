"""
detector.py
-----------
PPE Detection module for the Smart Construction Site Safety Monitoring system.

This module provides a placeholder detector that returns dummy detection results.
The architecture is designed so that replacing `dummy_detector` with an actual
YOLOv11 inference function requires minimal changes — simply swap out the
`_run_inference` method in the `PPEDetector` class.

Future Integration:
    Replace the body of `PPEDetector._run_inference()` with:
        from ultralytics import YOLO
        model = YOLO("best.pt")
        results = model(image_path)
        ... parse results into the standard DetectionResult format ...
"""

import os
import random
from typing import List, Dict, Any, Optional, Protocol


# ---------------------------------------------------------------------------
# Type Definitions
# ---------------------------------------------------------------------------

class DetectionResult:
    """Represents a single worker's PPE detection result."""

    PPE_ITEMS = ("helmet", "vest", "gloves", "goggles")

    def __init__(
        self,
        worker_id: int,
        helmet: Optional[bool],
        vest: Optional[bool],
        gloves: Optional[bool],
        goggles: Optional[bool],
    ) -> None:
        """
        Initialise a detection result for one worker.

        Args:
            worker_id: Unique identifier for the detected worker.
            helmet:    True if a hard hat/helmet is detected.
            vest:      True if a high-visibility vest is detected.
            gloves:    True if protective gloves are detected.
            goggles:   True if safety goggles are detected.
        """
        self.id: int = worker_id
        self.helmet: Optional[bool] = helmet
        self.vest: Optional[bool] = vest
        self.gloves: Optional[bool] = gloves
        self.goggles: Optional[bool] = goggles

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the result to a plain dictionary."""
        return {
            "id": self.id,
            "helmet": self.helmet,
            "vest": self.vest,
            "gloves": self.gloves,
            "goggles": self.goggles,
        }

    @property
    def missing_ppe(self) -> List[str]:
        """Return a list of PPE items that are NOT detected for this worker."""
        missing = []
        for item in self.PPE_ITEMS:
            if getattr(self, item) is False:
                missing.append(item.capitalize())
        return missing

    @property
    def is_compliant(self) -> bool:
        """Return True only when every PPE item is present."""
        return len(self.missing_ppe) == 0


# ---------------------------------------------------------------------------
# Inference Protocol — for Dependency Injection
# ---------------------------------------------------------------------------

class InferenceBackend(Protocol):
    """
    Protocol (interface) that any inference backend must satisfy.

    To plug in YOLOv11, create a class that implements this protocol and
    pass it to PPEDetector via the constructor.
    """

    def predict(
        self,
        image_path: str,
        save_annotated_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run inference on an image and return raw detection dictionaries.

        Args:
            image_path: Absolute path to the image file.
            save_annotated_path: Optional path to save annotated detection image.

        Returns:
            A list of dicts, each containing:
                {
                    "id": int,
                    "helmet": bool,
                    "vest": bool,
                    "gloves": bool,
                    "goggles": bool,
                }
        """
        ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Placeholder (Dummy) Backend
# ---------------------------------------------------------------------------

class DummyBackend:
    """
    Placeholder inference backend that returns randomised detection results.

    Replace this class (or pass a different backend to PPEDetector) to
    integrate real YOLOv11 inference without modifying any other module.
    """

    # Range of workers to simulate per image
    MIN_WORKERS: int = 2
    MAX_WORKERS: int = 6

    # Probability that any given PPE item is worn (makes results more realistic)
    PPE_WEAR_PROBABILITY: float = 0.70

    def predict(
        self,
        image_path: str,
        save_annotated_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate deterministic-but-varied dummy detections based on image name.

        The random seed is derived from the image filename so that the same
        image always produces the same result during a single session.

        Args:
            image_path: Path to the uploaded image (used only as a seed).

        Returns:
            List of worker detection dictionaries.
        """
        # Seed from filename for reproducibility per image
        seed = sum(ord(c) for c in os.path.basename(image_path))
        rng = random.Random(seed)

        num_workers = rng.randint(self.MIN_WORKERS, self.MAX_WORKERS)
        detections: List[Dict[str, Any]] = []

        for worker_id in range(1, num_workers + 1):
            detections.append(
                {
                    "id": worker_id,
                    "helmet": rng.random() < self.PPE_WEAR_PROBABILITY,
                    "vest": rng.random() < self.PPE_WEAR_PROBABILITY,
                    "gloves": rng.random() < self.PPE_WEAR_PROBABILITY,
                    "goggles": rng.random() < self.PPE_WEAR_PROBABILITY,
                }
            )

        return detections


# ---------------------------------------------------------------------------
# Main Detector Class
# ---------------------------------------------------------------------------

class PPEDetector:
    """
    High-level PPE detector that converts raw backend output into typed results.

    Designed with Dependency Injection so the inference backend can be swapped
    without altering this class or any downstream module.

    Example (placeholder):
        detector = PPEDetector()
        results = detector.detect("path/to/image.jpg")

    Example (future YOLOv11):
        from my_yolo_backend import YOLOv11Backend
        detector = PPEDetector(backend=YOLOv11Backend("best.pt"))
        results = detector.detect("path/to/image.jpg")
    """

    def __init__(self, backend: Optional[InferenceBackend] = None) -> None:
        """
        Initialise the detector.

        Args:
            backend: An object satisfying the InferenceBackend protocol.
                     Defaults to DummyBackend if not provided.
        """
        self._backend: InferenceBackend = backend if backend is not None else DummyBackend()

    def detect(self, image_path: str, save_annotated_path: Optional[str] = None) -> List[DetectionResult]:
        """
        Run detection on an image and return structured results.

        Args:
            image_path: Path to the image file.
            save_annotated_path: Optional path to save annotated detection image with boxes.

        Returns:
            A list of DetectionResult objects, one per detected worker.

        Raises:
            FileNotFoundError: If the image file does not exist.
            ValueError:        If the backend returns malformed data.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        import inspect
        sig = inspect.signature(self._backend.predict)
        if "save_annotated_path" in sig.parameters:
            raw_results = self._backend.predict(image_path, save_annotated_path=save_annotated_path)
        else:
            raw_results = self._backend.predict(image_path)

        if not isinstance(raw_results, list):
            raise ValueError("Inference backend must return a list of detection dicts.")

        return [self._parse_result(r) for r in raw_results]

    @staticmethod
    def _parse_result(raw: Dict[str, Any]) -> DetectionResult:
        """
        Convert a raw detection dictionary into a typed DetectionResult.

        Args:
            raw: Dictionary with keys: id, helmet, vest, gloves, goggles.

        Returns:
            A DetectionResult instance.

        Raises:
            ValueError: If required keys are missing.
        """
        required_keys = {"id", "helmet", "vest", "gloves", "goggles"}
        missing_keys = required_keys - raw.keys()
        if missing_keys:
            raise ValueError(f"Detection result missing keys: {missing_keys}")

        return DetectionResult(
            worker_id=int(raw["id"]),
            helmet=raw["helmet"],
            vest=raw["vest"],
            gloves=raw["gloves"],
            goggles=raw["goggles"],
        )

    def detect_as_dicts(self, image_path: str) -> List[Dict[str, Any]]:
        """
        Convenience wrapper — returns detections as plain dicts.

        Args:
            image_path: Path to the image file.

        Returns:
            List of serialised DetectionResult dictionaries.
        """
        return [r.to_dict() for r in self.detect(image_path)]
