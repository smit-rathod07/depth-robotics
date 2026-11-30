"""
Human Pose Skeleton (YOLOv11n-Pose) & Facial Expression (MediaPipe)
====================================================================
Provides anatomical understanding of humans and worn accessories:
  1. YOLOv11n-Pose (MPS, ~14ms): 17-keypoint human skeleton, eliminates false
     "person" detections (such as caps/hats/bags), and classifies body actions
     (HAND RAISED, REACHING, LEANING, HEAD TURNED).
  2. MediaPipe FaceLandmarker (CPU XNNPACK, ~3.5ms): 52 facial blendshapes to
     detect real-time expressions (Smiling, Surprised, Speaking, Serious, Blinking).
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import torch
from ultralytics import YOLO


# Standard COCO 17-keypoint skeleton connections
POSE_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head (nose, eyes, ears)
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Shoulders & arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]

# Key facial contour indices from 468-landmark mesh (subtle clean overlay)
FACE_DRAW_INDICES = [
    # Left & right eyebrow highlights + mouth corners/center + eye centers
    70, 63, 105, 66, 107,
    336, 296, 334, 293, 300,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 78, 13, 14,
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


def _containment(inner: list[int], outer: list[int]) -> float:
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_inner = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / float(area_inner)


class HumanPoseAndExpressions:
    """Combines YOLOv11n-Pose skeletons and MediaPipe facial blendshapes."""

    def __init__(self, base_dir: str, device: str = "mps"):
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"

        pose_path = os.path.join(base_dir, "yolo11n-pose.pt")
        if not os.path.exists(pose_path):
            pose_path = "yolo11n-pose.pt"
        print(f"[Pose] Loading {pose_path} on {self.device}...")
        self.pose_model = YOLO(pose_path)
        dummy = np.zeros((416, 416, 3), dtype=np.uint8)
        self.pose_model.predict(dummy, device=self.device, imgsz=416, verbose=False)
        print("[Pose] Warmed up!")

        self.face_landmarker = None
        face_task = os.path.join(base_dir, "face_landmarker.task")
        if os.path.exists(face_task):
            try:
                base_opts = mp_python.BaseOptions(model_asset_path=face_task)
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    output_face_blendshapes=True,
                    num_faces=4,
                    min_face_detection_confidence=0.45,
                    min_face_presence_confidence=0.45,
                )
                self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                print("[Face] MediaPipe FaceLandmarker + 52 blendshapes ready!")
            except Exception as e:
                print(f"[Face] Init warning: {e}")

    def analyze(self, bgr_frame: np.ndarray, run_pose: bool = True, run_face: bool = True) -> dict:
        """
        Run human pose skeleton + facial expression detection.

        Returns dict with:
          - poses: list of {box, conf, keypoints (17x3), action}
          - faces: list of {box, center, expression, points}
        """
        h, w = bgr_frame.shape[:2]
        poses: list[dict] = []
        faces: list[dict] = []

        if run_pose:
            res = self.pose_model.predict(
                bgr_frame, device=self.device, imgsz=416, conf=0.35, verbose=False
            )[0]
            if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                kpts_xy = res.keypoints.xy.cpu().numpy()
                kpts_conf = (
                    res.keypoints.conf.cpu().numpy()
                    if res.keypoints.conf is not None
                    else np.ones((len(boxes), 17), dtype=np.float32)
                )
                for b, c, xy, kc in zip(boxes, confs, kpts_xy, kpts_conf):
                    kpts = np.concatenate([xy, kc[:, None]], axis=1)  # (17, 3)
                    vis_count = int((kc >= 0.35).sum())
                    if vis_count < 3:
                        continue
                    action = self._classify_pose_action(kpts)
                    poses.append({
                        "box": [int(v) for v in b],
                        "conf": float(c),
                        "keypoints": kpts,
                        "vis_count": vis_count,
                        "action": action,
                    })

        if run_face and self.face_landmarker is not None:
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            f_res = self.face_landmarker.detect(mp_img)
            if f_res.face_landmarks:
                for idx, lm_list in enumerate(f_res.face_landmarks):
                    xs = [lm.x * w for lm in lm_list]
                    ys = [lm.y * h for lm in lm_list]
                    fbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                    fcx = (fbox[0] + fbox[2]) * 0.5
                    fcy = (fbox[1] + fbox[3]) * 0.5
                    expr = "Neutral"
                    if f_res.face_blendshapes and idx < len(f_res.face_blendshapes):
                        expr = self._classify_expression(f_res.face_blendshapes[idx])
                    pts = [(int(lm_list[i].x * w), int(lm_list[i].y * h)) for i in FACE_DRAW_INDICES if i < len(lm_list)]
                    faces.append({
                        "box": fbox,
                        "center": (fcx, fcy),
                        "expression": expr,
                        "points": pts,
                    })

        return {"poses": poses, "faces": faces}

    @staticmethod
    def _classify_pose_action(kpts: np.ndarray) -> str:
        """Infer upper/full body posture & movement gestures from 17 COCO keypoints."""
        def valid(idx: int) -> bool:
            return kpts[idx, 2] >= 0.35

        # Wrist raised above shoulder -> HAND RAISED / WAVING
        l_raised = valid(9) and valid(5) and kpts[9, 1] < kpts[5, 1] - 15
        r_raised = valid(10) and valid(6) and kpts[10, 1] < kpts[6, 1] - 15
        if l_raised and r_raised:
            return "BOTH HANDS UP"
        if l_raised or r_raised:
            return "HAND RAISED"

        # Reaching horizontally outside shoulder width
        if valid(5) and valid(6):
            sh_w = max(20.0, abs(kpts[5, 0] - kpts[6, 0]))
            sh_cx = (kpts[5, 0] + kpts[6, 0]) * 0.5
            if (valid(9) and abs(kpts[9, 0] - sh_cx) > sh_w * 1.15) or (
                valid(10) and abs(kpts[10, 0] - sh_cx) > sh_w * 1.15
            ):
                return "REACHING"

            # Head orientation (nose relative to shoulder center / ears)
            if valid(0):
                nose_dx = (kpts[0, 0] - sh_cx) / sh_w
                if nose_dx > 0.32:
                    return "LOOKING RIGHT"
                if nose_dx < -0.32:
                    return "LOOKING LEFT"

        # Sitting vs Standing when hips & knees are visible
        if valid(11) and valid(13) and valid(12) and valid(14):
            hip_y = (kpts[11, 1] + kpts[12, 1]) * 0.5
            knee_y = (kpts[13, 1] + kpts[14, 1]) * 0.5
            sh_y = (kpts[5, 1] + kpts[6, 1]) * 0.5 if (valid(5) and valid(6)) else hip_y - 80
            torso = max(25.0, abs(hip_y - sh_y))
            if abs(knee_y - hip_y) < torso * 0.55:
                return "SITTING"
            return "STANDING"

        return "ACTIVE"

    @staticmethod
    def _classify_expression(blendshapes) -> str:
        """Map MediaPipe 52 ARKit blendshapes to crisp human facial expression."""
        b = {item.category_name: float(item.score) for item in blendshapes}
        smile = (b.get("mouthSmileLeft", 0.0) + b.get("mouthSmileRight", 0.0)) * 0.5
        jaw_open = b.get("jawOpen", 0.0)
        brow_up = b.get("browInnerUp", 0.0)
        brow_down = (b.get("browDownLeft", 0.0) + b.get("browDownRight", 0.0)) * 0.5
        blink = (b.get("eyeBlinkLeft", 0.0) + b.get("eyeBlinkRight", 0.0)) * 0.5

        if smile > 0.36:
            return "Smiling"
        if jaw_open > 0.30 and brow_up > 0.25:
            return "Surprised"
        if jaw_open > 0.22:
            return "Speaking"
        if blink > 0.55:
            return "Eyes Closed"
        if brow_down > 0.38:
            return "Focused"
        return "Neutral"

    @staticmethod
    def refine_detections(raw_dets: list[dict], pose_data: dict) -> list[dict]:
        """
        Use pose skeletons & facial landmarks to:
          1. Reject false "person" detections (like caps, bags, or torso sub-crops).
          2. Add missing high-confidence pose humans if YOLO-World missed one.
          3. Attach pose action & facial expression to each human detection.
          4. Tag headwear/eyewear relations (cap/spectacles worn by a person).
        """
        poses = pose_data.get("poses", [])
        faces = pose_data.get("faces", [])
        wearables = {"cap", "hat", "spectacles", "sunglasses", "eyeglasses", "headphones"}

        wearable_boxes = [d["box"] for d in raw_dets if d["label"].lower() in wearables]

        refined: list[dict] = []
        matched_pose_indices: set[int] = set()

        for d in raw_dets:
            lbl = d["label"].lower()
            if lbl != "person":
                refined.append(d)
                continue

            # Match against detected human skeletons
            best_pi = -1
            best_score = 0.0
            for pi, p in enumerate(poses):
                iou = _box_iou(d["box"], p["box"])
                cont = max(_containment(d["box"], p["box"]), _containment(p["box"], d["box"]))
                sc = iou + 0.5 * cont
                if sc > best_score:
                    best_score = sc
                    best_pi = pi

            # Check if this "person" box is actually just a cap/hat/small false box
            is_inside_wearable = any(_containment(d["box"], wb) > 0.55 for wb in wearable_boxes)
            if is_inside_wearable and d["confidence"] < 0.72:
                continue

            if poses:
                # If skeletons exist in scene, reject phantom low-conf "person" boxes with no skeleton
                if best_score < 0.22 and d["confidence"] < 0.68:
                    continue
                # Prevent duplicate person box around the same skeleton (e.g. cap labeled as 2nd person)
                if best_pi in matched_pose_indices and d["confidence"] < 0.75:
                    continue

            if best_pi >= 0 and best_score >= 0.22:
                matched_pose_indices.add(best_pi)
                d["pose_action"] = poses[best_pi]["action"]
                d["skeleton_idx"] = best_pi
                # Slightly boost confidence when corroborated by anatomical skeleton
                d["confidence"] = min(0.99, max(d["confidence"], 0.45 * d["confidence"] + 0.55 * poses[best_pi]["conf"]))
            else:
                d["pose_action"] = "ACTIVE"

            # Attach matching facial expression
            d["expression"] = ""
            for f in faces:
                fcx, fcy = f["center"]
                bx1, by1, bx2, by2 = d["box"]
                if bx1 <= fcx <= bx2 and by1 <= fcy <= by2:
                    d["expression"] = f["expression"]
                    break

            refined.append(d)

        # If pose model clearly sees a real person that YOLO-World missed, include them
        for pi, p in enumerate(poses):
            if pi in matched_pose_indices or p["conf"] < 0.55:
                continue
            # Avoid adding if already covered by a high-conf person box
            if any(_box_iou(p["box"], d["box"]) > 0.40 for d in refined if d["label"].lower() == "person"):
                continue
            expr = ""
            for f in faces:
                fcx, fcy = f["center"]
                bx1, by1, bx2, by2 = p["box"]
                if bx1 <= fcx <= bx2 and by1 <= fcy <= by2:
                    expr = f["expression"]
                    break
            refined.append({
                "label": "person",
                "raw_label": "person-pose",
                "confidence": round(p["conf"], 3),
                "box": p["box"],
                "pose_action": p["action"],
                "expression": expr,
                "skeleton_idx": pi,
            })

        return refined


def draw_pose_and_face_overlay(frame: np.ndarray, pose_data: dict, show_skeleton: bool = True) -> None:
    """Draw clean anatomical human skeletons and subtle facial contour points."""
    if not show_skeleton or not pose_data:
        return

    for p in pose_data.get("poses", []):
        kpts = p["keypoints"]
        # Draw skeleton bones in crisp cyan-teal
        for i, j in POSE_EDGES:
            if kpts[i, 2] >= 0.35 and kpts[j, 2] >= 0.35:
                pt1 = (int(kpts[i, 0]), int(kpts[i, 1]))
                pt2 = (int(kpts[j, 0]), int(kpts[j, 1]))
                cv2.line(frame, pt1, pt2, (240, 210, 40), 2, cv2.LINE_AA)

        # Draw visible joints
        for idx in range(17):
            if kpts[idx, 2] >= 0.35:
                pt = (int(kpts[idx, 0]), int(kpts[idx, 1]))
                cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 3, (0, 200, 255), -1, cv2.LINE_AA)

    for f in pose_data.get("faces", []):
        for pt in f.get("points", []):
            cv2.circle(frame, pt, 1, (180, 255, 180), -1, cv2.LINE_AA)
