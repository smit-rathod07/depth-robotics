"""
High-Precision Fused Detector (YOLO11m 640px + OpenImages-600 + YOLOE-4585 + Custom)
====================================================================================
Runs all three core pretrained vision backbones simultaneously on Apple MPS (~39 ms
total -> 18-25 Hz real-time AI, zero stale-cache lag):
  - Primary COCO-80:      yolo11m.pt         @ 640px FP16 (~14.9 ms)
  - Open-World Parts-601: yolov8s-oiv7.pt    @ 512px FP16 (~8.4 ms)
  - Universal 4,585-Cls:  yoloe-11s-seg-pf   @ 512px      (~16.0 ms)
Plus optional user-prompted YOLO-World classes & trained custom YOLO specialty classes,
with canonical synonym merging, background/room noise filtering, and human-region
clothing suppression so every object gets one crisp, accurate bounding box.
"""

import os
import threading
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld, YOLOE


CANONICAL_ALIASES: dict[str, str] = {
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "human": "person",
    "human body": "person",
    "human face": "human face",
    "glasses": "eyeglasses",
    "spectacles": "eyeglasses",
    "sunglasses": "eyeglasses",
    "reading glasses": "eyeglasses",
    "goggles": "eyeglasses",
    "tv": "monitor / tv",
    "tv genre": "monitor / tv",
    "television": "monitor / tv",
    "computer monitor": "monitor / tv",
    "monitor": "monitor / tv",
    "computer keyboard": "keyboard",
    "laptop keyboard": "keyboard",
    "musical keyboard": "keyboard",
    "computer mouse": "mouse",
    "laptop computer": "laptop",
    "notebook": "laptop",
    "paperback book": "book",
    "hardcover": "book",
    "water bottle": "bottle",
    "thermos": "bottle",
    "flask": "bottle",
    "coffee mug": "mug / cup",
    "cup": "mug / cup",
    "mug": "mug / cup",
    "teacup": "mug / cup",
    "stylus": "pen",
    "ballpoint pen": "pen",
    "fountain pen": "pen",
    "earphones": "headphones",
    "earbuds": "headphones",
    "headset": "headphones",
    "neckband": "headphones",
    "cell phone": "phone",
    "mobile phone": "phone",
    "smartphone": "phone",
    "iphone": "phone",
    "potted plant": "houseplant",
    "cap": "hat",
    "baseball cap": "hat",
}

SYNONYM_GROUPS: list[set[str]] = [
    {"person", "human face"},  # keep face inside person; merge same-label via exact match below
    {"eyeglasses"},
    {"monitor / tv"},
    {"keyboard"},
    {"mouse"},
    {"laptop"},
    {"book"},
    {"bottle", "mug / cup"},
    {"pen"},
    {"headphones"},
    {"phone"},
    {"hat"},
    {"clothing", "shirt", "dress shirt", "polo shirt", "t-shirt", "jacket", "coat", "bulletproof vest"},
]

SCENE_NOISE_LABELS: set[str] = {
    "room", "home interior", "interior", "laboratory", "office", "office building",
    "hospital room", "bedroom", "bedroom window", "living room", "living room window",
    "kitchen", "kitchen window", "window", "window frame", "window shade", "glass wall",
    "wall", "ceiling", "floor", "door", "doorframe", "curtain", "blinds", "lighting",
    "background", "space", "hallway", "corridor", "building", "house", "furniture",
    "desk", "office desk", "workbench", "dining table", "table", "countertop",
    "day bed", "heater", "rectangle", "decorative picture", "drawing pin",
    "sugar cube", "cigar box", "elastic band", "badge", "clothing", "shirt",
    "dress shirt", "polo shirt", "t-shirt", "jacket", "bulletproof vest",
    "street light", "poster",
}

APPAREL_NOISE_LABELS: set[str] = {
    "clothing", "shirt", "dress shirt", "polo shirt", "t-shirt", "jacket",
    "coat", "bulletproof vest", "neckband", "headphones", "badge", "tie",
}

SPECIALTY_CUSTOM_ALLOWED: set[str] = {
    "human face", "eyeglasses", "wristwatch", "coffee mug", "pen", "wallet", "keys",
    "desk lamp", "camera", "microphone", "arduino", "raspberry pi", "electric motor",
    "multimeter", "screwdriver", "soldering iron", "pcb circuit board", "oscilloscope",
    "drone", "safety helmet", "guitar",
}


def _canonical_label(raw: str) -> str:
    low = str(raw).strip().lower()
    return CANONICAL_ALIASES.get(low, low)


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


def _box_containment(inner: list[int], outer: list[int]) -> float:
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_i = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / float(area_i)


def _same_semantic_group(la: str, lb: str) -> bool:
    a, b = la.lower(), lb.lower()
    if a == b:
        return True
    for grp in SYNONYM_GROUPS[1:]:
        if a in grp and b in grp:
            return True
    return False


class FusionDetector:
    """High-precision synchronized multi-backbone detector on Apple MPS."""

    def __init__(
        self,
        base_dir: str,
        initial_custom_classes: list[str],
        imgsz: int = 512,
        device: str = "mps",
        speed_mode: str = "fluent",
    ):
        self.base_dir = base_dir
        self.imgsz = imgsz
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.use_half = (self.device == "mps")
        self.speed_mode = speed_mode if speed_mode in ("fluent", "precision") else "fluent"
        self.detector_profile = "universal"  # "universal" | "general_only" | "custom_only"
        self.lock = threading.Lock()
        self._pending_classes: list[str] | None = None
        self._user_added_world: list[str] = []
        self._frame_idx = 0

        coco_path = os.path.join(base_dir, "yolo11m.pt")
        if not os.path.exists(coco_path):
            coco_path = "yolo11m.pt"

        small_world = os.path.join(base_dir, "yolov8s-worldv2.pt")
        large_world = os.path.join(base_dir, "yolov8l-worldv2.pt")
        self.small_world_path = small_world if os.path.exists(small_world) else large_world
        self.large_world_path = large_world if os.path.exists(large_world) else small_world

        world_path = self.small_world_path if self.speed_mode == "fluent" else self.large_world_path
        print(f"[Fusion] Loading {os.path.basename(coco_path)} + OpenImages-600 + YOLOE-4585 ({self.speed_mode} mode on {self.device})...")
        self.coco_model = YOLO(coco_path)
        self.world_model = YOLOWorld(world_path)
        self.coco_names_set = {str(v).lower() for v in self.coco_model.names.values()}

        self.oiv7_model: YOLO | None = None
        oiv7_path = os.path.join(base_dir, "yolov8s-oiv7.pt")
        if not os.path.exists(oiv7_path):
            oiv7_path = "yolov8s-oiv7.pt"
        try:
            self.oiv7_model = YOLO(oiv7_path)
        except Exception as e:
            print(f"[Fusion] OpenImages-600 optional load notice: {e}")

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

        dummy = np.zeros((512, 512, 3), dtype=np.uint8)
        self.coco_model.predict(dummy, device=self.device, imgsz=640, half=self.use_half, verbose=False)
        self.world_model.predict(dummy, device=self.device, imgsz=512, verbose=False)
        if self.oiv7_model is not None:
            self.oiv7_model.predict(dummy, device=self.device, imgsz=512, half=self.use_half, verbose=False)
        if self.yoloe_model is not None:
            self.yoloe_model.predict(dummy, device=self.device, imgsz=512, verbose=False)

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
            f"[Fusion] Ready! Mode={self.speed_mode}, COCO=80@640px, OIV7={len(self.oiv7_model.names) if self.oiv7_model else 0}@512px, "
            f"YOLOE={len(self.yoloe_model.names) if self.yoloe_model else 0}@512px"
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
            target_world = self.small_world_path if mode == "fluent" else self.large_world_path
            self.world_model = YOLOWorld(target_world)
            self.world_model.set_classes(self.active_world_classes)
            dummy = np.zeros((512, 512, 3), dtype=np.uint8)
            self.world_model.predict(dummy, device=self.device, imgsz=512, verbose=False)
        print(f"[Fusion] Switched to {mode} mode ({os.path.basename(target_world)})")
        return self.speed_mode

    def _filter_world_classes(self, classes: list[str]) -> list[str]:
        # Keep YOLO-World focused strictly on clean custom targets not in COCO/OIV7 noise
        filtered = []
        seen = set()
        for c in classes:
            cl = str(c).strip().lower()
            if not cl or cl in seen or cl in self.coco_names_set or cl in SCENE_NOISE_LABELS:
                continue
            seen.add(cl)
            filtered.append(cl)
        return filtered[:18] or ["arduino", "raspberry pi", "multimeter", "soldering iron", "headphones"]

    def queue_class_update(self, classes: list[str]) -> None:
        filtered = self._filter_world_classes(classes)
        with self.lock:
            self._pending_classes = filtered
            self._user_added_world = filtered

    def load_custom_model(self, weights_path: str) -> None:
        try:
            m = YOLO(weights_path)
            dummy = np.zeros((512, 512, 3), dtype=np.uint8)
            m.predict(dummy, device=self.device, imgsz=512, half=self.use_half, verbose=False)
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
        """Run synchronized multi-backbone detection across COCO-80 + OIV7-600 + YOLOE-4585 + Custom."""
        coco_conf = max(0.24, float(conf_threshold))
        oiv7_conf = max(0.32, float(conf_threshold) + 0.05)
        yoloe_conf = max(0.42, float(conf_threshold) + 0.14)
        candidates: list[dict] = []

        with self.lock:
            self._frame_idx += 1
            if self._pending_classes is not None:
                self.active_world_classes = self._pending_classes
                self.world_model.set_classes(self.active_world_classes)
                self._pending_classes = None

            coco_sz = 640
            aux_sz = 512 if self.speed_mode == "fluent" else 640
            prof = self.detector_profile

            coco_res = None
            oiv7_res = None
            yoloe_res = None
            world_res = None
            custom_res = None

            if prof in ("universal", "general_only"):
                coco_res = self.coco_model.predict(
                    bgr_frame,
                    device=self.device,
                    conf=coco_conf,
                    iou=0.45,
                    imgsz=coco_sz,
                    half=self.use_half,
                    verbose=False,
                )[0]

            if prof == "universal":
                if self.oiv7_model is not None:
                    oiv7_res = self.oiv7_model.predict(
                        bgr_frame,
                        device=self.device,
                        conf=oiv7_conf,
                        iou=0.45,
                        imgsz=aux_sz,
                        half=self.use_half,
                        verbose=False,
                    )[0]

                if self.yoloe_model is not None:
                    yoloe_res = self.yoloe_model.predict(
                        bgr_frame,
                        device=self.device,
                        conf=yoloe_conf,
                        iou=0.45,
                        imgsz=aux_sz,
                        verbose=False,
                    )[0]

                # Run YOLO-World only when user explicitly added custom prompts or periodically in precision
                if (run_world is True and self._user_added_world) or (self.speed_mode == "precision" and self._frame_idx % 2 == 0):
                    world_res = self.world_model.predict(
                        bgr_frame,
                        device=self.device,
                        conf=max(0.42, coco_conf + 0.12),
                        iou=0.45,
                        imgsz=aux_sz,
                        verbose=False,
                    )[0]

            if prof == "custom_only" and self.custom_model is not None:
                custom_res = self.custom_model.predict(
                    bgr_frame,
                    device=self.device,
                    conf=max(0.30, coco_conf),
                    iou=0.45,
                    imgsz=512,
                    half=self.use_half,
                    verbose=False,
                )[0]
            elif prof == "universal" and self.custom_model is not None and len(getattr(self.custom_model, "names", {})) > 5:
                custom_res = self.custom_model.predict(
                    bgr_frame,
                    device=self.device,
                    conf=0.56,
                    iou=0.45,
                    imgsz=512,
                    half=self.use_half,
                    verbose=False,
                )[0]

        fh_frame, fw_frame = bgr_frame.shape[:2]
        frame_area = float(max(1, fh_frame * fw_frame))

        def collect(res, names_map, source_tag: str, bonus: float = 0.0):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                return
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                box_area = float(max(1, (x2 - x1) * (y2 - y1)))
                raw_label = str(names_map[cid]).strip()
                canon = _canonical_label(raw_label)

                # Universal noise rejection; allow close-up COCO objects to fill up to 96% of frame
                if canon in SCENE_NOISE_LABELS or raw_label.lower() in SCENE_NOISE_LABELS:
                    continue
                max_area_frac = 0.96 if source_tag == "coco-11m" else 0.72
                if canon != "person" and box_area > max_area_frac * frame_area:
                    continue
                if source_tag == "custom" and prof == "universal":
                    if canon not in SPECIALTY_CUSTOM_ALLOWED or box_area > 0.45 * frame_area:
                        continue

                display_label = memory.resolve_label(canon)
                c_val = float(conf)
                matched_id = None
                if source_tag == "coco-11m" and reid_gallery is not None and c_val < coco_conf:
                    ok, c_val, matched_id = reid_gallery.recover_low_conf(
                        bgr_frame, [x1, y1, x2, y2], display_label, c_val, coco_conf
                    )
                    if not ok:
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

        collect(coco_res, self.coco_model.names, "coco-11m", bonus=0.08)
        if oiv7_res is not None and self.oiv7_model is not None:
            collect(oiv7_res, self.oiv7_model.names, "oiv7-600", bonus=0.04)
        if yoloe_res is not None and self.yoloe_model is not None:
            collect(yoloe_res, self.yoloe_model.names, "yoloe-4585", bonus=0.02)
        if world_res is not None:
            collect(world_res, self.world_model.names, "world", bonus=0.01)
        if custom_res is not None and self.custom_model is not None:
            collect(custom_res, self.custom_model.names, "custom", bonus=0.02)

        # Suppress redundant apparel parts inside a person, false eyebrow "eyeglasses" <0.48,
        # and hand-on-chin false "phone" <0.72 overlapping a detected face
        person_boxes = [c["box"] for c in candidates if c["label"].lower() == "person" and c["confidence"] >= 0.50]
        face_boxes = [c["box"] for c in candidates if c["label"].lower() == "human face" and c["confidence"] >= 0.45]

        candidates.sort(key=lambda d: d["rank_score"], reverse=True)
        fused: list[dict] = []
        for cand in candidates:
            lbl_low = cand["label"].lower()
            if lbl_low in ("eyeglasses", "spectacles") and cand["confidence"] < 0.48:
                continue
            if lbl_low in ("phone", "cell phone") and cand["confidence"] < 0.72 and face_boxes:
                if any(_box_containment(cand["box"], fb) > 0.35 for fb in face_boxes):
                    continue
            if lbl_low in APPAREL_NOISE_LABELS and person_boxes:
                if any(_box_containment(cand["box"], pb) > 0.55 for pb in person_boxes):
                    continue
            if any(
                _same_semantic_group(cand["label"], k["label"]) and _box_iou(cand["box"], k["box"]) > 0.30
                for k in fused
            ):
                continue
            cand.pop("rank_score", None)
            fused.append(cand)
        return fused
