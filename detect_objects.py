"""
Real-Time Object Detection with YOLOv8 Nano
============================================
Draws bounding boxes (rectangles) around detected objects with:
  - Object class label (what it is)
  - Confidence percentage (how sure the model is)
  - Color-coded boxes per class
  - FPS counter for speed monitoring

Controls:
  Q  - Quit
  +  - Increase confidence threshold
  -  - Decrease confidence threshold
  S  - Save a screenshot

Runs on Apple MPS (Metal) GPU for speed.
"""

import cv2
import numpy as np
import time
from ultralytics import YOLO


# ─── Configuration ──────────────────────────────────────────────
MODEL_NAME = "yolo11n.pt"      # Nano model (~6MB, fastest)
CONFIDENCE_THRESHOLD = 0.35    # Minimum confidence to show a detection
INPUT_SIZE = 640               # YOLO input resolution (640 is sweet spot)
CAMERA_INDEX = 0               # 0 = default webcam

# Colors for different object classes (BGR format)
# We'll generate a unique color per class
np.random.seed(42)
CLASS_COLORS = {}


def get_color(class_id: int) -> tuple:
    """Get a consistent, visually distinct color for each class."""
    if class_id not in CLASS_COLORS:
        hue = (class_id * 47) % 180  # spread hues evenly
        color_hsv = np.array([[[hue, 220, 230]]], dtype=np.uint8)
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        CLASS_COLORS[class_id] = tuple(int(c) for c in color_bgr)
    return CLASS_COLORS[class_id]


def draw_detection(frame, box, label, confidence, class_id):
    """
    Draw a bounding box with label and confidence on the frame.

    The label appears on a filled rectangle above the bounding box
    showing: "object_name  87%"
    """
    x1, y1, x2, y2 = map(int, box)
    color = get_color(class_id)

    # Draw the bounding rectangle (thickness 2 for visibility)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Prepare the label text: "person 87%"
    conf_text = f"{label} {confidence:.0%}"

    # Measure text size for the background rectangle
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(
        conf_text, font, font_scale, thickness
    )

    # Draw filled rectangle behind the text (above the box)
    label_y1 = max(y1 - text_h - 10, 0)
    label_y2 = max(y1, text_h + 10)
    cv2.rectangle(
        frame,
        (x1, label_y1),
        (x1 + text_w + 8, label_y2),
        color,
        -1  # filled
    )

    # Draw the text in white on the filled rectangle
    cv2.putText(
        frame,
        conf_text,
        (x1 + 4, label_y2 - 4),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def main():
    # ─── Load YOLO model ────────────────────────────────────────
    print("Loading YOLO model...")
    model = YOLO(MODEL_NAME)

    # Try to use Apple Metal GPU for speed
    device = "mps"
    print(f"Using device: {device}")

    # Warm up the model with a dummy frame
    print("Warming up model (first inference is slow)...")
    dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    model.predict(dummy, device=device, verbose=False)
    print("Model ready!\n")

    # ─── Open camera ────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open camera. Check permissions in "
            "System Settings > Privacy & Security > Camera."
        )

    conf_threshold = CONFIDENCE_THRESHOLD
    frame_count = 0
    fps = 0.0
    fps_update_time = time.time()
    screenshot_count = 0

    print("=" * 50)
    print("  REAL-TIME OBJECT DETECTION")
    print("=" * 50)
    print(f"  Confidence threshold: {conf_threshold:.0%}")
    print("  Controls:")
    print("    Q     = Quit")
    print("    +/=   = Raise confidence threshold")
    print("    -     = Lower confidence threshold")
    print("    S     = Save screenshot")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame unavailable.")
            break

        t_start = time.time()

        # ─── Run detection ──────────────────────────────────────
        results = model.predict(
            frame,
            device=device,
            conf=conf_threshold,
            iou=0.45,          # NMS IoU threshold
            imgsz=INPUT_SIZE,
            verbose=False,
            half=False,        # MPS doesn't support FP16 for all ops
        )

        # ─── Draw all detections ────────────────────────────────
        detections = results[0]
        num_objects = 0

        if detections.boxes is not None and len(detections.boxes) > 0:
            boxes = detections.boxes.xyxy.cpu().numpy()
            confidences = detections.boxes.conf.cpu().numpy()
            class_ids = detections.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                label = model.names[cls_id]
                draw_detection(frame, box, label, conf, cls_id)
                num_objects += 1

        # ─── FPS calculation (smoothed) ─────────────────────────
        frame_count += 1
        elapsed = time.time() - fps_update_time
        if elapsed >= 0.5:  # update FPS display every 0.5s
            fps = frame_count / elapsed
            frame_count = 0
            fps_update_time = time.time()

        inference_ms = (time.time() - t_start) * 1000

        # ─── HUD overlay ────────────────────────────────────────
        hud_lines = [
            f"FPS: {fps:.1f}  |  Inference: {inference_ms:.0f}ms",
            f"Objects: {num_objects}  |  Threshold: {conf_threshold:.0%}",
        ]

        for i, line in enumerate(hud_lines):
            y = 30 + i * 28
            # Shadow
            cv2.putText(frame, line, (12, y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3,
                        cv2.LINE_AA)
            # Text
            cv2.putText(frame, line, (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                        cv2.LINE_AA)

        # ─── Display ────────────────────────────────────────────
        cv2.imshow("Object Detection - YOLOv8 Nano", frame)

        # ─── Keyboard controls ──────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            conf_threshold = min(conf_threshold + 0.05, 0.95)
            print(f"  Threshold → {conf_threshold:.0%}")
        elif key == ord("-"):
            conf_threshold = max(conf_threshold - 0.05, 0.05)
            print(f"  Threshold → {conf_threshold:.0%}")
        elif key == ord("s"):
            screenshot_count += 1
            fname = f"detection_screenshot_{screenshot_count}.jpg"
            cv2.imwrite(fname, frame)
            print(f"  Saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone.")


if __name__ == "__main__":
    main()
