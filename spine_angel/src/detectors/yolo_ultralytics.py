from typing import List
import numpy as np
from src.core.types import Detection
from ultralytics import YOLO

class UltralyticsYOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.35, iou: float = 0.45):
        
        self.model = YOLO(model_name)
        self.conf = conf
        self.iou = iou

    def detect_person(self, frame_bgr: np.ndarray) -> List[Detection]:
        """
        사람만 디텍션 하기 위해서 0번 클래스만 필터링
        """
        res = self.model.predict(frame_bgr, conf=self.conf, iou=self.iou, verbose=False)[0]
        dets: List[Detection] = []
        if res.boxes is None:
            return dets

        for b in res.boxes:
            cls = int(b.cls.item())
            if cls != 0:
                continue
            conf = float(b.conf.item())
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            dets.append(Detection(bbox=(x1, y1, x2, y2), conf=conf, cls=cls))
        return dets
