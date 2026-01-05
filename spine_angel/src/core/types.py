from dataclasses import dataclass
from typing import List, Optional, Tuple

BBox = Tuple[int, int, int, int]

@dataclass
class Detection:
    bbox: BBox
    conf: float
    cls: int = 0

@dataclass
class Track:
    track_id: int
    bbox: BBox
    conf: float = 1.0

@dataclass
class PoseResult:
    kps: Optional[List[Tuple[float, float, float]]] = None
    ok: bool = False
