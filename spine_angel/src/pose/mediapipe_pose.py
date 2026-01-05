import cv2
from src.core.types import PoseResult
import mediapipe as mp

class MediaPipePose:
    def __init__(self):
        
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def infer_on_crop(self, crop_bgr):
        """
        Returns 33 landmarks in crop-normalized coordinates.
        """
        if crop_bgr is None or crop_bgr.size < 10:
            return PoseResult(ok=False)

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return PoseResult(ok=False)

        kps = [(lm.x, lm.y, lm.visibility) for lm in res.pose_landmarks.landmark]
        return PoseResult(kps=kps, ok=True)
