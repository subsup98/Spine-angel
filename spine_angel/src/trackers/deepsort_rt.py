from typing import List
import numpy as np
from src.core.types import Detection, Track
from src.trackers.base import BaseTracker


class DeepSortRealtimeTracker(BaseTracker):
    def __init__(self, max_lost: int = 30):
        """
        deep_sort_realtime: easiest python integration for DeepSORT-like tracking.
        """
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.ds = DeepSort(
            max_age=max_lost,
            n_init=2,
            nms_max_overlap=1.0,
            embedder="mobilenet",
            half=True,  # works on many setups; if issues set False
            bgr=True,
        )

    def update(self, frame_bgr: np.ndarray, detections: List[Detection]) -> List[Track]:
        """
        deep_sort_realtime input:
          [ [x, y, w, h], conf, class ]
        """
        ds_in = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            ds_in.append(([x1, y1, x2 - x1, y2 - y1], d.conf, d.cls))

        tracks = self.ds.update_tracks(ds_in, frame=frame_bgr)

        out: List[Track] = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            out.append(Track(track_id=int(t.track_id), bbox=(x1, y1, x2, y2), conf=1.0))
        return out
