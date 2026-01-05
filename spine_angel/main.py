import time
import cv2

from src.detectors.yolo_ultralytics import UltralyticsYOLODetector
from src.trackers.deepsort_rt import DeepSortRealtimeTracker
from src.pose.mediapipe_pose import MediaPipePose
from src.vis.draw import draw_box_id, draw_pose_points


def clamp_bbox(bbox, w, h):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return (x1, y1, x2, y2)


def kps_crop_to_frame(kps_norm, bbox):
    """
    kps_norm: (x_norm, y_norm, vis) in crop coordinate
    bbox: (x1, y1, x2, y2) in frame coordinate
    """
    x1, y1, x2, y2 = bbox
    cw, ch = (x2 - x1), (y2 - y1)
    out = []
    for xn, yn, vis in kps_norm:
        out.append((x1 + xn * cw, y1 + yn * ch, vis))
    return out


def main():
    # --- config (baseline) ---
    source = 0  # webcam. put video path string to test on video
    yolo_model = "yolov8n.pt"
    yolo_conf = 0.35
    yolo_iou = 0.45

    max_lost = 30
    pose_every_n = 1  # set 2~3 if too slow

    # --- init modules ---
    detector = UltralyticsYOLODetector(model_name=yolo_model, conf=yolo_conf, iou=yolo_iou)
    tracker = DeepSortRealtimeTracker(max_lost=max_lost)
    pose = MediaPipePose()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera/video source")

    # --- window ---
    window_name = "YOLO + DeepSORT + MediaPipe Pose (Baseline)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    # --- perf (EMA FPS + rolling averages) ---
    fps_ema = 0.0
    alpha = 0.1  # smoothing factor

    n = 0
    sum_det = 0.0
    sum_trk = 0.0
    sum_pose = 0.0
    sum_frame = 0.0
    report_every = 60  # print averages every N frames

    # --- pose cache ---
    frame_idx = 0
    pose_cache = {}  # track_id -> last kps in frame coords

    while True:
        t_frame0 = time.perf_counter()

        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        do_pose = (frame_idx % pose_every_n == 0)

        # --- detection ---
        t_det0 = time.perf_counter()
        detections = detector.detect_person(frame)
        t_det = time.perf_counter() - t_det0

        # --- tracking ---
        t_trk0 = time.perf_counter()
        tracks = tracker.update(frame, detections)
        t_trk = time.perf_counter() - t_trk0

        # --- pose (overall time for all tracks) ---
        t_pose0 = time.perf_counter()
        for tr in tracks:
            tr.bbox = clamp_bbox(tr.bbox, w, h)
            draw_box_id(frame, tr)

            if do_pose:
                x1, y1, x2, y2 = tr.bbox
                crop = frame[y1:y2, x1:x2]
                pres = pose.infer_on_crop(crop)
                if pres.ok and pres.kps:
                    pose_cache[tr.track_id] = kps_crop_to_frame(pres.kps, tr.bbox)

            if tr.track_id in pose_cache:
                draw_pose_points(frame, pose_cache[tr.track_id])

        t_pose = time.perf_counter() - t_pose0

        # --- frame total ---
        t_frame = time.perf_counter() - t_frame0

        # FPS EMA
        fps = 1.0 / max(t_frame, 1e-9)
        fps_ema = fps if fps_ema == 0.0 else (alpha * fps + (1 - alpha) * fps_ema)

        # accumulate for rolling averages
        n += 1
        sum_det += t_det
        sum_trk += t_trk
        sum_pose += t_pose
        sum_frame += t_frame

        # overlay
        cv2.putText(frame, f"FPS: {fps_ema:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        cv2.putText(
            frame,
            f"det {t_det*1000:.1f}ms | trk {t_trk*1000:.1f}ms | pose {t_pose*1000:.1f}ms | frame {t_frame*1000:.1f}ms",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

        # periodic console report
        if n % report_every == 0:
            avg_fps = report_every / max(sum_frame, 1e-9)
            print(
                f"[avg over {report_every} frames] "
                f"FPS {avg_fps:.2f} | "
                f"det {sum_det/report_every*1000:.2f}ms | "
                f"trk {sum_trk/report_every*1000:.2f}ms | "
                f"pose {sum_pose/report_every*1000:.2f}ms | "
                f"frame {sum_frame/report_every*1000:.2f}ms"
            )
            sum_det = sum_trk = sum_pose = sum_frame = 0.0

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
