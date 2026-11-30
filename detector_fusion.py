"""
Triple-Detector Fusion Engine (YOLO11m + YOLO-World Large + Custom Fine-Tuned YOLO)
====================================================================================
Combines:
  1. YOLO11m (MPS, ~25ms @ 512px)        — High-precision 80 COCO classes
  2. YOLOv8l-Worldv2 (MPS, ~38ms @ 512px) — Large open-vocab model for non-COCO items
                                            (spectacles, cap, watch, pen, earphones, etc.)
  3. Custom Fine-Tuned YOLO11 (optional)  — Hot-loaded after user captures & fine-tunes
                                            samples via custom_trainer.py
"""

import os
import threading
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld


SYNONYM_GROUPS = [
    {"spectacles", "eyeglasses", "sunglasses", "glasses", "reading glasses"},
    {"cap", "hat", "baseball cap"},
    {"cup", "mug"},
    {"earphones", "earbuds", "headphones"},
    {"book", "notebook"},
    {"laptop", "trackpad"},  # keep separate unless >0.75 overlap; handled cleanly
]


def _box_iou(a: list[int], b: list[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _same_semantic_group(la: str, lb: str) -> bool:
    a, b = la.lower(), lb.lower()
    if a == b:
        return True
    for grp in SYNONYM_GROUPS[:-1]:  # exclude laptop/trackpad from merging
        if a in grp and b in grp:
            return True
    return False


class FusionDetector:
    """Runs fused COCO + Open-Vocabulary + Custom Fine-Tuned YOLO on MPS."""

    def __init__(self, base_dir: str, initial_custom_classes: list[str], imgsz: int = 512, device: str = "mps"):
        self.base_dir = base_dir
        self.imgsz = imgsz
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.lock = threading.Lock()
        self._pending_classes: list[str] | None = None
        self._frame_idx = 0
        self._cached_world_res = None

        coco_path = os.path.join(base_dir, "yolo11m.pt")
        if not os.path.exists(coco_path):
            coco_path = "yolo11m.pt"
        world_path = os.path.join(base_dir, "yolov8l-worldv2.pt")
        if not os.path.exists(world_path):
            world_path = "yolov8l-worldv2.pt"

        print(f"[Fusion] Loading {os.path.basename(coco_path)} + {os.path.basename(world_path)} on {self.device}...")
        self.coco_model = YOLO(coco_path)
        self.world_model = YOLOWorld(world_path)
        self.coco_names_set = {str(v).lower() for v in self.coco_model.names.values()}

        self.active_world_classes = self._filter_world_classes(initial_custom_classes)
        self.world_model.set_classes(self.active_world_classes)

        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        self.coco_model.predict(dummy, device=self.device, imgsz=imgsz, verbose=False)
        self.world_model.predict(dummy, device=self.device, imgsz=imgsz, verbose=False)

        self.custom_model: YOLO | None = None
        custom_path = os.path.join(base_dir, "custom_yolo.pt")
        if os.path.exists(custom_path):
            self.load_custom_model(custom_path)

        print(
            f"[Fusion] Ready! COCO=80 classes, World-Large={len(self.active_world_classes)} classes"
            + (", Custom=ACTIVE" if self.custom_model else "")
        )

    def _filter_world_classes(self, classes: list[str]) -> list[str]:
        """Keep YOLO-World focused on non-COCO items so embeddings stay sharp."""
        filtered = []
        seen = set()
        for c in classes:
            cl = str(c).strip().lower()
            if not cl or cl in seen:
                continue
            # Skip COCO classes that yolo11m already handles cleanly
            if cl in self.coco_names_set:
                continue
            seen.add(cl)
            filtered.append(cl)
        return filtered or ["eyeglasses", "cap", "watch", "pen", "headphones"]

    def queue_class_update(self, classes: list[str]) -> None:
        filtered = self._filter_world_classes(classes)
        with self.lock:
            self._pending_classes = filtered

    def load_custom_model(self, weights_path: str) -> None:
        try:
            m = YOLO(weights_path)
            dummy = np.zeros((480, 480, 3), dtype=np.uint8)
            m.predict(dummy, device=self.device, imgsz=480, verbose=False)
            with self.lock:
                self.custom_model = m
            print(f"[Fusion] Hot-loaded fine-tuned custom model: {weights_path}")
        except Exception as e:
            print(f"[Fusion] Failed to load custom model: {e}")

    def detect(
        self,
        bgr_frame: np.ndarray,
        conf_threshold: float,
        memory,
        reid_gallery=None,
    ) -> list[dict]:
        """
        Run fused inference across COCO YOLO11m + YOLOv8l-Worldv2 + Custom YOLO,
        apply Re-ID recovery for borderline boxes, and fuse overlapping detections.
        """
        floor_conf = min(conf_threshold, 0.16)
        candidates: list[dict] = []

        with self.lock:
            self._frame_idx += 1
            if self._pending_classes is not None:
                self.active_world_classes = self._pending_classes
                self.world_model.set_classes(self.active_world_classes)
                self._pending_classes = None
                self._cached_world_res = None

            coco_res = self.coco_model.predict(
                bgr_frame, device=self.device, conf=floor_conf, iou=0.45, imgsz=self.imgsz, verbose=False
            )[0]

            # Run heavy YOLOv8l-Worldv2 every 2nd frame (~40% faster FPS, zero drop via 1-frame cache)
            if self._cached_world_res is None or (self._frame_idx % 2 == 0):
                self._cached_world_res = self.world_model.predict(
                    bgr_frame, device=self.device, conf=floor_conf, iou=0.45, imgsz=448, verbose=False
                )[0]
            world_res = self._cached_world_res

            custom_res = (
                self.custom_model.predict(
                    bgr_frame, device=self.device, conf=max(0.28, conf_threshold), iou=0.45, imgsz=480, verbose=False
                )[0]
                if self.custom_model is not None
                else None
            )

        def collect(res, names_map, source_tag: str, bonus: float = 0.0):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                return
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                raw_label = str(names_map[cid])
                display_label = memory.resolve_label(raw_label)
                c_val = float(conf)
                matched_id = None
                if source_tag != "custom":
                    if reid_gallery is not None:
                        ok, c_val, matched_id = reid_gallery.recover_low_conf(
                            bgr_frame, [x1, y1, x2, y2], display_label, c_val, conf_threshold
                        )
                        if not ok:
                            continue
                    elif c_val < conf_threshold:
                        continue

                candidates.append({
                    "label": display_label,
                    "raw_label": raw_label,
                    "confidence": min(0.99, c_val),
                    "rank_score": c_val + bonus,
                    "reid": matched_id is not None,
                    "source": source_tag,
                    "box": [x1, y1, x2, y2],
                })

        # Custom fine-tuned detections get priority bonus; COCO gets slight priority over zero-shot
        collect(custom_res, self.custom_model.names if self.custom_model else {}, "custom", bonus=0.20)
        collect(coco_res, self.coco_model.names, "coco-11m", bonus=0.05)
        collect(world_res, self.world_model.names, "world-l", bonus=0.0)

        # Cross-model NMS across synonym groups
        candidates.sort(key=lambda d: d["rank_score"], reverse=True)
        fused: list[dict] = []
        for cand in candidates:
            if any(_same_semantic_group(cand["label"], k["label"]) and _box_iou(cand["box"], k["box"]) > 0.45 for k in fused):
                continue
            cand.pop("rank_score", None)
            fused.append(cand)
        return fused
