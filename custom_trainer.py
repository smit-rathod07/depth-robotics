"""
Live Sample Capture & Custom YOLO Fine-Tuning Pipeline
======================================================
Allows the user to teach the robot new/hard objects directly from the webcam:
  1. Depth- & YOLO-assisted foreground auto-boxing captures clean YOLO-format
     images + labels into `custom_dataset/`.
  2. Fine-tunes YOLO11 (`yolo11n.pt` / `yolo11s.pt`) on Apple MPS in background
     and outputs `custom_yolo.pt` for hot-reloading into live detection.
"""

import json
import os
import threading
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO


class CustomFineTuner:
    """Manages webcam dataset capture and background YOLO11 fine-tuning."""

    def __init__(self, base_dir: str, on_model_ready=None):
        self.base_dir = base_dir
        self.dataset_dir = os.path.join(base_dir, "custom_dataset")
        self.images_dir = os.path.join(self.dataset_dir, "images", "train")
        self.labels_dir = os.path.join(self.dataset_dir, "labels", "train")
        self.meta_path = os.path.join(self.dataset_dir, "classes.json")
        self.yaml_path = os.path.join(self.dataset_dir, "data.yaml")
        self.output_weights = os.path.join(base_dir, "custom_yolo.pt")
        self.on_model_ready = on_model_ready

        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)

        self.lock = threading.Lock()
        self.classes: list[str] = []
        self.sample_counts: dict[str, int] = {}
        self.status = {
            "state": "idle",        # idle | training | ready | error
            "message": "Hold an object close and click Capture to build your custom dataset.",
            "epoch": 0,
            "total_epochs": 25,
            "has_custom_model": os.path.exists(self.output_weights),
        }
        self._load_meta()

    def _load_meta(self) -> None:
        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r") as f:
                    d = json.load(f)
                self.classes = list(d.get("classes", []))
                self.sample_counts = dict(d.get("counts", {}))
            except Exception:
                pass

    def _save_meta(self) -> None:
        with open(self.meta_path, "w") as f:
            json.dump({"classes": self.classes, "counts": self.sample_counts}, f, indent=2)

    @staticmethod
    def auto_foreground_box(
        bgr_frame: np.ndarray,
        depth_map: np.ndarray | None,
        detections: list[dict],
        target_label: str,
    ) -> list[int]:
        """
        Propose the best bounding box for the object being held up:
          1. If a detector box already matches `target_label` near center, use it.
          2. Otherwise, use Depth Anything V2 to segment the closest foreground
             object inside the central capture window.
          3. Fallback to a clean central ROI box.
        """
        h, w = bgr_frame.shape[:2]
        lbl = target_label.strip().lower()

        # 1. Existing matching box near center
        center_matches = [
            d for d in detections
            if d["label"].lower() == lbl and 0.15 <= d.get("cx_norm", 0.5) <= 0.85
        ]
        if center_matches:
            best = max(center_matches, key=lambda d: d["confidence"])
            return list(best["box"])

        # 2. Depth foreground segmentation in central region (exclude person body edges if possible)
        if depth_map is not None:
            dh, dw = depth_map.shape[:2]
            ry1, ry2 = int(dh * 0.15), int(dh * 0.90)
            rx1, rx2 = int(dw * 0.20), int(dw * 0.80)
            roi = depth_map[ry1:ry2, rx1:rx2]
            if roi.size > 0:
                thresh = float(np.percentile(roi, 76))
                mask = (roi >= thresh).astype(np.uint8) * 255
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > (roi.size * 0.03):
                        bx, by, bw, bh = cv2.boundingRect(largest)
                        x1 = int(((rx1 + bx) / dw) * w)
                        y1 = int(((ry1 + by) / dh) * h)
                        x2 = int(((rx1 + bx + bw) / dw) * w)
                        y2 = int(((ry1 + by + bh) / dh) * h)
                        if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                            return [
                                max(0, x1 - 10),
                                max(0, y1 - 10),
                                min(w, x2 + 10),
                                min(h, y2 + 10),
                            ]

        # 3. Clean central ROI fallback
        return [int(w * 0.30), int(h * 0.22), int(w * 0.70), int(h * 0.78)]

    def capture_sample(
        self,
        bgr_frame: np.ndarray,
        label: str,
        depth_map: np.ndarray | None = None,
        detections: list[dict] | None = None,
    ) -> dict:
        """Save one labeled image + YOLO .txt bounding box for `label`."""
        name = label.strip().lower()
        if not name:
            return {"ok": False, "msg": "Enter a class name first."}

        h, w = bgr_frame.shape[:2]
        box = self.auto_foreground_box(bgr_frame, depth_map, detections or [], name)
        x1, y1, x2, y2 = box

        with self.lock:
            if name not in self.classes:
                self.classes.append(name)
            cls_id = self.classes.index(name)
            count = self.sample_counts.get(name, 0) + 1
            self.sample_counts[name] = count
            self._save_meta()

        stamp = f"{name.replace(' ', '_')}_{int(time.time() * 1000)}"
        img_path = os.path.join(self.images_dir, f"{stamp}.jpg")
        lbl_path = os.path.join(self.labels_dir, f"{stamp}.txt")

        cv2.imwrite(img_path, bgr_frame)

        xc = ((x1 + x2) * 0.5) / float(w)
        yc = ((y1 + y2) * 0.5) / float(h)
        bw = max(1, x2 - x1) / float(w)
        bh = max(1, y2 - y1) / float(h)
        with open(lbl_path, "w") as f:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        return {
            "ok": True,
            "label": name,
            "count": count,
            "box": box,
            "msg": f"Captured '{name}' (#{count} samples).",
        }

    def start_training(self, epochs: int = 25) -> dict:
        """Launch non-blocking YOLO11 fine-tuning on captured samples."""
        with self.lock:
            if self.status["state"] == "training":
                return {"ok": False, "msg": "Training is already running."}
            total_samples = sum(self.sample_counts.values())
            if total_samples < 5 or not self.classes:
                return {
                    "ok": False,
                    "msg": f"Need at least 5 captured samples to fine-tune (currently {total_samples}).",
                }
            classes_copy = list(self.classes)
            self.status.update({
                "state": "training",
                "message": f"Fine-tuning YOLO11 on {total_samples} samples ({len(classes_copy)} classes)…",
                "epoch": 0,
                "total_epochs": epochs,
            })

        # Write dataset YAML
        names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes_copy))
        yaml_content = (
            f"path: {self.dataset_dir}\n"
            f"train: images/train\n"
            f"val: images/train\n"
            f"names:\n{names_yaml}\n"
        )
        with open(self.yaml_path, "w") as f:
            f.write(yaml_content)

        threading.Thread(target=self._train_worker, args=(epochs,), daemon=True).start()
        return {"ok": True, "msg": "Fine-tuning started in background!"}

    def _train_worker(self, epochs: int) -> None:
        try:
            base_weights = os.path.join(self.base_dir, "yolo11n.pt")
            if not os.path.exists(base_weights):
                base_weights = "yolo11n.pt"

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model = YOLO(base_weights)

            def on_epoch_end(trainer):
                with self.lock:
                    self.status["epoch"] = int(trainer.epoch + 1)
                    self.status["message"] = f"Fine-tuning epoch {trainer.epoch + 1}/{epochs}…"

            model.add_callback("on_train_epoch_end", on_epoch_end)
            model.train(
                data=self.yaml_path,
                epochs=epochs,
                imgsz=480,
                batch=8,
                device=device,
                project=os.path.join(self.dataset_dir, "runs"),
                name="custom_tune",
                exist_ok=True,
                verbose=False,
                plots=False,
            )

            best_pt = os.path.join(self.dataset_dir, "runs", "custom_tune", "weights", "best.pt")
            if os.path.exists(best_pt):
                import shutil
                shutil.copy2(best_pt, self.output_weights)
                with self.lock:
                    self.status.update({
                        "state": "ready",
                        "message": "Custom YOLO model trained & active!",
                        "has_custom_model": True,
                    })
                if self.on_model_ready:
                    self.on_model_ready(self.output_weights)
            else:
                with self.lock:
                    self.status.update({"state": "error", "message": "Training finished without best.pt."})
        except Exception as e:
            with self.lock:
                self.status.update({"state": "error", "message": f"Training failed: {str(e)[:160]}"})

    def get_state(self) -> dict:
        with self.lock:
            return {
                **self.status,
                "classes": list(self.classes),
                "counts": dict(self.sample_counts),
                "total_samples": sum(self.sample_counts.values()),
            }
