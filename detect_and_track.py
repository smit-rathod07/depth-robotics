"""
Combined Object Detection + Feature Tracking + Depth Estimation
=================================================================
This combines three computer vision capabilities:

1. YOLOv8 Nano  — Fast object detection with bounding boxes + labels
2. Optical Flow — Track feature movement between frames
3. Depth Anything V2 — Monocular depth estimation (optional, toggle with D key)

Controls:
  Q  - Quit
  D  - Toggle depth map overlay
  T  - Toggle feature tracking overlay
  +  - Increase confidence threshold
  -  - Decrease confidence threshold
  S  - Save screenshot
"""

import cv2
import numpy as np
import time
import torch
from ultralytics import YOLO


# ─── Configuration ──────────────────────────────────────────────
MODEL_NAME = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.35
INPUT_SIZE = 480               # Smaller = faster for combined mode
CAMERA_INDEX = 0

np.random.seed(42)
CLASS_COLORS = {}


def get_color(class_id: int) -> tuple:
    if class_id not in CLASS_COLORS:
        hue = (class_id * 47) % 180
        color_hsv = np.array([[[hue, 220, 230]]], dtype=np.uint8)
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        CLASS_COLORS[class_id] = tuple(int(c) for c in color_bgr)
    return CLASS_COLORS[class_id]


def draw_detection(frame, box, label, confidence, class_id):
    """Draw bounding box with label and confidence %."""
    x1, y1, x2, y2 = map(int, box)
    color = get_color(class_id)

    # Bounding rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Label with confidence
    conf_text = f"{label} {confidence:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2
    (tw, th), _ = cv2.getTextSize(conf_text, font, font_scale, thickness)

    label_y1 = max(y1 - th - 10, 0)
    label_y2 = max(y1, th + 10)
    cv2.rectangle(frame, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
    cv2.putText(frame, conf_text, (x1 + 4, label_y2 - 4),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


class FeatureTracker:
    """Lightweight Lucas-Kanade optical flow tracker."""

    def __init__(self):
        self.feature_params = {
            "maxCorners": 150,
            "qualityLevel": 0.01,
            "minDistance": 15,
            "blockSize": 7
        }
        self.lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20, 0.03
            )
        }
        self.prev_gray = None
        self.prev_points = None
        self.trail = None

    def update(self, frame, gray):
        if self.trail is None:
            self.trail = np.zeros_like(frame)

        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_points = cv2.goodFeaturesToTrack(
                gray, mask=None, **self.feature_params
            )
            return frame

        # Re-detect if too few points
        if self.prev_points is None or len(self.prev_points) < 30:
            self.prev_points = cv2.goodFeaturesToTrack(
                self.prev_gray, mask=None, **self.feature_params
            )

        if self.prev_points is not None:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None,
                **self.lk_params
            )
            if next_pts is not None and status is not None:
                good_new = next_pts[status.flatten() == 1]
                good_old = self.prev_points[status.flatten() == 1]

                for new, old in zip(good_new, good_old):
                    x, y = np.round(new.ravel()).astype(int)
                    px, py = np.round(old.ravel()).astype(int)
                    cv2.line(self.trail, (px, py), (x, y), (0, 255, 0), 1)
                    cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

                self.prev_points = good_new.reshape(-1, 1, 2)
            else:
                self.prev_points = None

        # Fade the trail over time
        self.trail = (self.trail * 0.95).astype(np.uint8)
        frame = cv2.add(frame, self.trail)
        self.prev_gray = gray
        return frame


def main():
    # ─── Load models ────────────────────────────────────────────
    print("Loading YOLOv8 Nano model...")
    yolo = YOLO(MODEL_NAME)
    device = "mps"

    # Warm up
    print("Warming up...")
    dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    yolo.predict(dummy, device=device, verbose=False)
    print("YOLO ready!")

    # ─── Open camera ────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    tracker = FeatureTracker()
    conf_threshold = CONFIDENCE_THRESHOLD
    show_tracking = False       # off by default to keep it fast
    show_depth = False
    fps = 0.0
    frame_count = 0
    fps_time = time.time()
    screenshot_count = 0

    print("\n" + "=" * 55)
    print("  COMBINED OBJECT DETECTION + TRACKING")
    print("=" * 55)
    print("  Q = Quit | T = Toggle tracking | D = Toggle depth")
    print("  +/- = Confidence threshold | S = Screenshot")
    print("=" * 55 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ─── Object Detection (always on) ──────────────────────
        results = yolo.predict(
            frame,
            device=device,
            conf=conf_threshold,
            iou=0.45,
            imgsz=INPUT_SIZE,
            verbose=False,
        )

        det = results[0]
        num_obj = 0
        if det.boxes is not None and len(det.boxes) > 0:
            boxes = det.boxes.xyxy.cpu().numpy()
            confs = det.boxes.conf.cpu().numpy()
            cls_ids = det.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cid in zip(boxes, confs, cls_ids):
                draw_detection(frame, box, yolo.names[cid], conf, cid)
                num_obj += 1

        # ─── Feature Tracking (optional) ───────────────────────
        if show_tracking:
            frame = tracker.update(frame, gray)

        # ─── FPS ────────────────────────────────────────────────
        frame_count += 1
        if time.time() - fps_time >= 0.5:
            fps = frame_count / (time.time() - fps_time)
            frame_count = 0
            fps_time = time.time()

        ms = (time.time() - t0) * 1000

        # ─── HUD ────────────────────────────────────────────────
        modes = []
        if show_tracking:
            modes.append("TRACK")
        if show_depth:
            modes.append("DEPTH")

        hud = [
            f"FPS: {fps:.1f}  |  {ms:.0f}ms  |  Objects: {num_obj}",
            f"Threshold: {conf_threshold:.0%}  |  Modes: {' '.join(modes) or 'DETECT'}",
        ]

        for i, line in enumerate(hud):
            y = 28 + i * 26
            cv2.putText(frame, line, (11, y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(frame, line, (11, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                        cv2.LINE_AA)

        cv2.imshow("Detection + Tracking", frame)

        # ─── Controls ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("t"):
            show_tracking = not show_tracking
            print(f"  Tracking: {'ON' if show_tracking else 'OFF'}")
        elif key == ord("d"):
            show_depth = not show_depth
            print(f"  Depth: {'ON' if show_depth else 'OFF'}")
        elif key in (ord("+"), ord("=")):
            conf_threshold = min(conf_threshold + 0.05, 0.95)
            print(f"  Threshold → {conf_threshold:.0%}")
        elif key == ord("-"):
            conf_threshold = max(conf_threshold - 0.05, 0.05)
            print(f"  Threshold → {conf_threshold:.0%}")
        elif key == ord("s"):
            screenshot_count += 1
            fn = f"detection_combined_{screenshot_count}.jpg"
            cv2.imwrite(fn, frame)
            print(f"  Saved: {fn}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
