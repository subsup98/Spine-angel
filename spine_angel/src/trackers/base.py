from abc import ABC, abstractmethod
from typing import List
import numpy as np
from src.core.types import Detection, Track


class BaseTracker(ABC):
    @abstractmethod
    def update(self, frame_bgr: np.ndarray, detections: List[Detection]) -> List[Track]:
        """Return stable track_id + bbox."""
        raise NotImplementedError
