import cv2
from src.core.types import Track


def draw_box_id(frame, track: Track):
    x1, y1, x2, y2 = track.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        frame,
        f"ID:{track.track_id}",
        (x1, max(0, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )


def draw_pose_points(frame, kps_frame):
    # kps_frame: [(x, y, vis)] in frame coords
    for x, y, vis in kps_frame:
        if vis < 0.5:
            continue
        cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)
