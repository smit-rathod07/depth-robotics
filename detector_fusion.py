"""
High-Speed Fused Detector (YOLO11m FP16 + YOLOv8s-Worldv2 + Custom YOLO)
=========================================================================
Supports two live runtime profiles:
  - "fluent" (default):
      * Primary COCO: yolo11m.pt @ 384px FP16 (~33ms on Apple MPS)
      * Open-Vocab:   yolov8s-worldv2.pt @ 384px staggered every 3rd AI tick (~35ms)
      -> Delivers ~20-28 Hz primary detections with minimal MPS contention!
  - "precision":
      * Primary COCO: yolo11m.pt @ 512px FP16 (~43ms)
      * Open-Vocab:   yolov8l-worldv2.pt @ 448px staggered every 2nd AI tick
      -> Maximum small-object sensitivity when accuracy outweighs frame rate.
"""

import os
import threading
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld, YOLOE


SYNONYM_GROUPS = [
    {"spectacles", "eyeglasses", "sunglasses", "glasses", "reading glasses"},
    {"cap", "hat", "baseball cap"},
    {"cup", "mug"},
    {"earphones", "earbuds", "headphones", "neckband"},
    {"book", "notebook"},
    {"person", "man", "woman", "boy", "girl", "human", "human body", "researcher"},
    {"laptop", "trackpad"},  # keep separate unless >0.75 overlap
]

SCENE_NOISE_LABELS = {
    "room", "home interior", "interior", "laboratory", "office", "bedroom",
    "living room", "kitchen", "wall", "ceiling", "floor", "lighting",
    "background", "space", "hallway", "corridor", "building", "house",
}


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
    for grp in SYNONYM_GROUPS[:-1]:
        if a in grp and b in grp:
            return True
    return False


class FusionDetector:
    """Fused COCO + Open-Vocabulary + Custom Fine-Tuned YOLO with fast MPS profile."""

    def __init__(
        self,
        base_dir: str,
        initial_custom_classes: list[str],
        imgsz: int = 384,
        device: str = "mps",
        speed_mode: str = "fluent",
    ):
        self.base_dir = base_dir
        self.imgsz = imgsz
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.use_half = (self.device == "mps")
        self.speed_mode = speed_mode if speed_mode in ("fluent", "precision") else "fluent"
        self.detector_profile = "universal"  # "universal" (4585+80+world+custom) | "general_only" | "custom_only"
        self.lock = threading.Lock()
        self._pending_classes: list[str] | None = None
        self._frame_idx = 0
        self._cached_world_res = None
        self._cached_yoloe_res = None
        self._cached_oiv7_res = None

        coco_path = os.path.join(base_dir, "yolo11m.pt")
        if not os.path.exists(coco_path):
            coco_path = "yolo11m.pt"

        # Use fast yolov8s-worldv2 by default for fluent tracking; fall back cleanly if missing
        small_world = os.path.join(base_dir, "yolov8s-worldv2.pt")
        large_world = os.path.join(base_dir, "yolov8l-worldv2.pt")
        self.small_world_path = small_world if os.path.exists(small_world) else large_world
        self.large_world_path = large_world if os.path.exists(large_world) else small_world

        world_path = self.small_world_path if self.speed_mode == "fluent" else self.large_world_path
        print(f"[Fusion] Loading {os.path.basename(coco_path)} + {os.path.basename(world_path)} + OpenImages-600 + YOLOE-4585 ({self.speed_mode} mode on {self.device})...")
        self.coco_model = YOLO(coco_path)
        self.world_model = YOLOWorld(world_path)
        self.coco_names_set = {str(v).lower() for v in self.coco_model.names.values()}

        # OpenImages V7 600-class detector (animals, plants, tools, human parts, furniture, instruments)
        self.oiv7_model: YOLO | None = None
        oiv7_path = os.path.join(base_dir, "yolov8s-oiv7.pt")
        if not os.path.exists(oiv7_path):
            oiv7_path = "yolov8s-oiv7.pt"
        try:
            self.oiv7_model = YOLO(oiv7_path)
        except Exception as e:
            print(f"[Fusion] OpenImages-600 optional load notice: {e}")

        # Prompt-Free YOLOE (4,585 living + non-living categories)
        self.yoloe_model: YOLOE | None = None
        yoloe_path = os.path.join(base_dir, "yoloe-11s-seg-pf.pt")
        if not os.path.exists(yoloe_path):
            yoloe_path = "yoloe-11s-seg-pf.pt"
        try:
            self.yoloe_model = YOLOE(yoloe_path)
        except Exception as e:
            print(f"[Fusion] YOLOE-PF optional load notice: {e}")

        self.active_world_classes = self._filter_world_classes(initial_custom_classes)
        self.world_model.set_classes(self.active_world_classes)

        dummy = np.zeros((384, 384, 3), dtype=np.uint8)
        self.coco_model.predict(dummy, device=self.device, imgsz=384, half=self.use_half, verbose=False)
        self.world_model.predict(dummy, device=self.device, imgsz=384, verbose=False)
        if self.oiv7_model is not None:
            self.oiv7_model.predict(dummy, device=self.device, imgsz=384, half=self.use_half, verbose=False)
        if self.yoloe_model is not None:
            self.yoloe_model.predict(dummy, device=self.device, imgsz=384, verbose=False)

        self.custom_model: YOLO | None = None
        for cand_pt in (
            os.path.join(base_dir, "weights", "universal_best.pt"),
            os.path.join(base_dir, "custom_yolo.pt"),
            os.path.join(base_dir, "weights", "everyday_best.pt"),
        ):
            if os.path.exists(cand_pt):
                self.load_custom_model(cand_pt)
                break

        print(
            f"[Fusion] Ready! Mode={self.speed_mode}, COCO=80, OIV7={len(self.oiv7_model.names) if self.oiv7_model else 0}, "
            f"YOLOE={len(self.yoloe_model.names) if self.yoloe_model else 0}, World={len(self.active_world_classes)}"
            + (", Custom=ACTIVE" if self.custom_model else "")
        )

    def set_detector_profile(self, profile: str) -> str:
        if profile in ("universal", "general_only", "custom_only"):
            with self.lock:
                self.detector_profile = profile
        return self.detector_profile

    def set_speed_mode(self, mode: str) -> str:
        mode = "precision" if mode == "precision" else "fluent"
        if mode == self.speed_mode:
            return self.speed_mode
        with self.lock:
            self.speed_mode = mode
            self._cached_world_res = None
            target_world = self.small_world_path if mode == "fluent" else self.large_world_path
            self.world_model = YOLOWorld(target_world)
            self.world_model.set_classes(self.active_world_classes)
            dummy = np.zeros((384, 384, 3), dtype=np.uint8)
            self.world_model.predict(dummy, device=self.device, imgsz=384, verbose=False)
        print(f"[Fusion] Switched to {mode} mode ({os.path.basename(target_world)})")
        return self.speed_mode

    def _filter_world_classes(self, classes: list[str]) -> list[str]:
        seed_universal = [
            "human face", "eyeglasses", "wristwatch", "headphones", "coffee mug", "pen",
            "wallet", "keys", "desk lamp", "camera", "microphone", "arduino", "raspberry pi",
            "electric motor", "multimeter", "screwdriver", "houseplant", "flower", "guitar",
            "shoes", "jacket", "tablet", "charger", "bluetooth speaker", "notebooks",
        ]
        filtered = []
        seen = set()
        for c in list(classes) + seed_universal:
            cl = str(c).strip().lower()
            if not cl or cl in seen:
                continue
            if cl in self.coco_names_set:
                continue
            seen.add(cl)
            filtered.append(cl)
        return filtered[:48] or seed_universal[:24]

    def queue_class_update(self, classes: list[str]) -> None:
        filtered = self._filter_world_classes(classes)
        with self.lock:
            self._pending_classes = filtered

    def load_custom_model(self, weights_path: str) -> None:
        try:
            m = YOLO(weights_path)
            dummy = np.zeros((416, 416, 3), dtype=np.uint8)
            m.predict(dummy, device=self.device, imgsz=416, half=self.use_half, verbose=False)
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
        run_world: bool | None = None,
        lens_engine=None,
    ) -> list[dict]:
        """Run fast fused detection across COCO + OIV7-600 + YOLOE-4585 + Open-Vocab + Custom + CLIP Lens."""
        floor_conf = min(conf_threshold, 0.18)
        candidates: list[dict] = []

        with self.lock:
            self._frame_idx += 1
            if self._pending_classes is not None:
                self.active_world_classes = self._pending_classes
                self.world_model.set_classes(self.active_world_classes)
                self._pending_classes = None
                self._cached_world_res = None

            coco_sz = 512 if self.speed_mode == "fluent" else 640
            world_sz = 448 if self.speed_mode == "fluent" else 512
            prof = self.detector_profile
            slot = self._frame_idx % 3  # Rotate secondary experts rapidly so boxes never go stale

            coco_res = None
            world_res = None
            yoloe_res = None
            oiv7_res = None
            custom_res = None

            if prof in ("universal", "general_only"):
                coco_res = self.coco_model.predict(
                    bgr_frame,
                    device=self.device,
                    conf=floor_conf,
                    iou=0.45,
                    imgsz=coco_sz,
                    half=self.use_half,
                    verbose=False,
                )[0]

            if prof == "universal":
                # Rotate 1 secondary expert per cycle while keeping cached detections active
                if self.oiv7_model is not None:
                    if self._cached_oiv7_res is None or slot == 0 or self.speed_mode == "precision":
                        self._cached_oiv7_res = self.oiv7_model.predict(
                            bgr_frame,
                            device=self.device,
                            conf=max(0.18, conf_threshold - 0.05),
                            iou=0.45,
                            imgsz=448 if self.speed_mode == "fluent" else 512,
                            half=self.use_half,
                            verbose=False,
                        )[0]
                    oiv7_res = self._cached_oiv7_res

                run_w_now = (run_world is True) or (self._cached_world_res is None) or (
                    (slot == 1) if self.speed_mode == "fluent" else True
                )
                if run_w_now:
                    self._cached_world_res = self.world_model.predict(
                        bgr_frame,
                        device=self.device,
                        conf=floor_conf,
                        iou=0.45,
                        imgsz=world_sz,
                        verbose=False,
                    )[0]
                world_res = self._cached_world_res

                if self.yoloe_model is not None:
                    run_oe_now = (self._cached_yoloe_res is None) or (
                        (slot == 2) if self.speed_mode == "fluent" else True
                    )
                    if run_oe_now:
                        self._cached_yoloe_res = self.yoloe_model.predict(
                            bgr_frame,
                            device=self.device,
                            conf=max(0.20, conf_threshold - 0.03),
                            iou=0.45,
                            imgsz=448 if self.speed_mode == "fluent" else 512,
                            verbose=False,
                        )[0]
                    yoloe_res = self._cached_yoloe_res

            if prof == "custom_only" and self.custom_model is not None:
                custom_res = self.custom_model.predict(
                    bgr_frame,
                    device=self.device,
                    conf=max(0.22, conf_threshold),
                    iou=0.45,
                    imgsz=512,
                    half=self.use_half,
                    verbose=False,
                )[0]
            elif prof == "universal" and self.custom_model is not None and len(getattr(self.custom_model, "names", {})) > 5:
                # Run fine-tuned universal model every 2nd tick in fluent (or every tick in precision)
                if getattr(self, "_cached_custom_res", None) is None or (self._frame_idx % 2 == 0) or self.speed_mode == "precision":
                    self._cached_custom_res = self.custom_model.predict(
                        bgr_frame,
                        device=self.device,
                        conf=max(0.24, conf_threshold - 0.02),
                        iou=0.45,
                        imgsz=512,
                        half=self.use_half,
                        verbose=False,
                    )[0]
                custom_res = getattr(self, "_cached_custom_res", None)

        def collect(res, names_map, source_tag: str, bonus: float = 0.0):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                return
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            fh_frame, fw_frame = bgr_frame.shape[:2]
            frame_area = float(max(1, fh_frame * fw_frame))
            for box, conf, cid in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                raw_label = str(names_map[cid])
                rl_low = raw_label.lower().strip()
                if source_tag == "yoloe-4585":
                    box_area = float(max(1, (x2 - x1) * (y2 - y1)))
                    if rl_low in SCENE_NOISE_LABELS or (rl_low != "person" and box_area > 0.70 * frame_area):
                        continue
                if rl_low in ("man", "woman", "boy", "girl", "human", "human body"):
                    raw_label = "person"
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

        collect(custom_res, self.custom_model.names if self.custom_model else {}, "custom", bonus=0.22)
        collect(coco_res, self.coco_model.names, "coco-11m", bonus=0.06)
        if oiv7_res is not None and self.oiv7_model is not None:
            collect(oiv7_res, self.oiv7_model.names, "oiv7-600", bonus=0.03)
        collect(world_res, self.world_model.names, "world-s" if self.speed_mode == "fluent" else "world-l", bonus=0.02)
        if yoloe_res is not None and self.yoloe_model is not None:
            collect(yoloe_res, self.yoloe_model.names, "yoloe-4585", bonus=0.0)

        candidates.sort(key=lambda d: d["rank_score"], reverse=True)
        fused: list[dict] = []
        for cand in candidates:
            if any(_same_semantic_group(cand["label"], k["label"]) and _box_iou(cand["box"], k["box"]) > 0.34 for k in fused):
                continue
            cand.pop("rank_score", None)
            # Instant Google-Lens CLIP vector refinement on learned custom/web concepts
            if (
                lens_engine is not None
                and getattr(lens_engine, "ready", False)
                and cand["label"].lower() != "person"
                and len(getattr(lens_engine, "proto_labels", [])) > 0
                and cand["confidence"] < 0.78
            ):
                bx1, by1, bx2, by2 = cand["box"]
                crop = bgr_frame[max(0, by1):max(1, by2), max(0, bx1):max(1, bx2)]
                if crop.size > 0 and min(crop.shape[:2]) >= 28:
                    matches = lens_engine.match_visual_memory(crop, top_k=1)
                    if matches and matches[0]["similarity"] >= 0.85:
                        cand["label"] = matches[0]["label"]
                        cand["confidence"] = min(0.99, max(cand["confidence"], matches[0]["similarity"]))
                        cand["source"] = "lens-clip"
            fused.append(cand)
        return fused
