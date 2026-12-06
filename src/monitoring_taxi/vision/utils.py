from dataclasses import dataclass

import numpy as np

from src.monitoring_taxi.vision.detection import PersonDetection


@dataclass
class Track:
    track_id: int
    detection: PersonDetection
    frames_since_update: int = 0
    embedding: np.ndarray | None = None
