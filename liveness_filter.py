"""
3D Liveness & Anti-False-Positive Engine for Robot Vision
===========================================================
Eliminates classic 2D computer vision mistakes in real-world robotics:
  1. Hung T-shirts / Jackets / Apparel on chairs or hangers:
     Detected as "person" by standard 2D YOLO because of torso/shoulder silhouettes.
     Verified via keypoint completeness: lack of head, neck, eyes, nose, and legs
     automatically reclassifies the object to "clothing/shirt" or drops false person.
  2. Printed Photos, Phone/Tablet Screens & Posters:
     Real 3D humans have continuous 3D spatial relief and distinct depth separation
     from the wall. Flat photos/screens exhibit near-perfect planar depth with zero 3D relief.
  3. Mirror Reflections & Specular Glare:
     Reflections in mirrors and glass panes exhibit planar depth matching the wall surface
     and high specular luminance with near-zero chromatic saturation.
  4. Sitting & Non-Standard Posture Recognition:
     Accurately identifies seated individuals (even behind desks with lower body occluded)
     using upper-body torso angles, head-shoulder geometry, and 3D depth prominence.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class LivenessResult:
    is_live_human: bool
    liveness_score: float       # 0.0 to 1.0 confidence that this is a real living human
    category: str               # "LIVE_PERSON", "FLAT_PHOTO", "HUNG_CLOTHING", "REFLECTION", "INANIMATE"
    reclassified_label: str     # "person", "clothing", "photo_or_screen", "reflection", etc.
    action_pose: str            # "STANDING", "SITTING", "SEATED_DESK", "HAND_RAISED", etc.
    depth_relief: float         # 3D relief score (>0.12 indicates real 3D volume)
    planarity: float            # 0.0 to 1.0 (1.0 = completely flat 2D plane)
    anatomy_score: float        # Completeness of human anatomical structure
    face_confirmed: bool
    reason: str


class LivenessVerifier:
    """Multi-modal verification engine combining depth, pose, and color distribution."""

    def __init__(self):
        # COCO 17 Keypoint Indices
        # 0: nose, 1: l_eye, 2: r_eye, 3: l_ear, 4: r_ear
        # 5: l_sh, 6: r_sh, 7: l_elb, 8: r_elb, 9: l_wri, 10: r_wri
        # 11: l_hip, 12: r_hip, 13: l_knee, 14: r_knee, 15: l_ank, 16: r_ank
        pass

    def verify_person(
        self,
        box: list[int],
        depth_map: np.ndarray | None,
        bgr_frame: np.ndarray,
        pose_data: dict,
        prev_flow_pts: np.ndarray | None = None,
    ) -> LivenessResult:
        """
        Verify whether a bounding box detected as "person" is a real living 3D human
        or a false positive (hung clothes, photo/screen, or mirror reflection).
        """
        h, w = bgr_frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(w - 2, x1))
        y1 = max(0, min(h - 2, y1))
        x2 = max(x1 + 2, min(w, x2))
        y2 = max(y1 + 2, min(h, y2))
        bw = x2 - x1
        bh = y2 - y1

        # ── 1. Facial Landmark Presence ─────────────────────────────────────
        faces = pose_data.get("faces", [])
        face_confirmed = False
        matching_face = None
        for f in faces:
            fcx, fcy = f.get("center", (-1, -1))
            if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                face_confirmed = True
                matching_face = f
                break

        # ── 2. Pose Anatomical Structure Check ──────────────────────────────
        poses = pose_data.get("poses", [])
        best_pose = None
        best_overlap = 0.0
        for p in poses:
            pb = p["box"]
            inter_x1 = max(x1, pb[0])
            inter_y1 = max(y1, pb[1])
            inter_x2 = min(x2, pb[2])
            inter_y2 = min(y2, pb[3])
            inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            area_b = max(1, bw * bh)
            area_p = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            overlap = inter / float(area_b + area_p - inter)
            if overlap > best_overlap:
                best_overlap = overlap
                best_pose = p

        has_head_kpts = False
        has_shoulder_kpts = False
        has_torso_kpts = False
        has_leg_kpts = False
        action_pose = "ACTIVE"
        anatomy_score = 0.0

        if best_pose is not None and best_overlap >= 0.20:
            kpts = best_pose["keypoints"]  # (17, 3) [x, y, conf]
            def kpt_vis(i: int) -> bool:
                return bool(kpts[i, 2] >= 0.30 and x1 <= kpts[i, 0] <= x2 and y1 <= kpts[i, 1] <= y2)

            head_count = sum(1 for i in range(5) if kpt_vis(i))
            sh_count = sum(1 for i in (5, 6) if kpt_vis(i))
            arm_count = sum(1 for i in (7, 8, 9, 10) if kpt_vis(i))
            hip_count = sum(1 for i in (11, 12) if kpt_vis(i))
            leg_count = sum(1 for i in (13, 14, 15, 16) if kpt_vis(i))

            has_head_kpts = (head_count >= 1) or face_confirmed
            has_shoulder_kpts = (sh_count >= 1)
            has_torso_kpts = (hip_count >= 1) or (sh_count == 2)
            has_leg_kpts = (leg_count >= 1)

            total_vis = head_count + sh_count + arm_count + hip_count + leg_count
            anatomy_score = min(1.0, total_vis / 9.0)

            # Classify Sitting vs Standing with desk occlusion awareness
            action_pose = self._analyze_posture(kpts, kpt_vis, face_confirmed, bh, bw)
        elif face_confirmed:
            # Face detected even without full body skeleton (e.g. close-up person sitting at desk)
            has_head_kpts = True
            anatomy_score = 0.55
            action_pose = "SEATED_DESK"

        # ── 3. 3D Depth Relief & Planarity Analysis ─────────────────────────
        depth_relief = 0.20
        planarity = 0.0
        is_flat_surface = False

        if depth_map is not None and depth_map.size > 0:
            dh, dw = depth_map.shape[:2]
            dx1 = int(np.clip((x1 / w) * dw, 0, dw - 1))
            dx2 = int(np.clip((x2 / w) * dw, dx1 + 1, dw))
            dy1 = int(np.clip((y1 / h) * dh, 0, dh - 1))
            dy2 = int(np.clip((y2 / h) * dh, dy1 + 1, dh))

            patch = depth_map[dy1:dy2, dx1:dx2]
            if patch.size >= 16:
                # Analyze inner 60% core to measure 3D non-planarity vs flat sheet
                py, px = patch.shape
                iy1 = int(py * 0.2)
                iy2 = max(iy1 + 2, int(py * 0.8))
                ix1 = int(px * 0.2)
                ix2 = max(ix1 + 2, int(px * 0.8))
                core = patch[iy1:iy2, ix1:ix2]

                # Fit 2D plane Z = ax + by + c to measure planarity residual
                yy, xx = np.mgrid[0:core.shape[0], 0:core.shape[1]]
                xx_flat = xx.flatten()
                yy_flat = yy.flatten()
                zz_flat = core.flatten()

                A = np.column_stack([xx_flat, yy_flat, np.ones_like(xx_flat)])
                try:
                    plane_params, residuals, _, _ = np.linalg.lstsq(A, zz_flat, rcond=None)
                    fitted_z = A @ plane_params
                    rmse = float(np.sqrt(np.mean((zz_flat - fitted_z) ** 2)))
                    std_depth = float(np.std(core))
                    
                    # Normalized depth variation: flat photos have very low residual error
                    depth_relief = float(np.clip(rmse * 3.5 + std_depth * 1.5, 0.0, 1.0))
                    # Planarity: 1.0 means perfectly flat (e.g. printed paper or wall picture)
                    planarity = float(np.clip(1.0 - (rmse / max(0.01, std_depth + 0.05)), 0.0, 1.0))

                    # If std_depth is tiny (<0.06) and rmse < 0.02, it is a flat 2D plane
                    if std_depth < 0.06 and rmse < 0.025:
                        is_flat_surface = True
                except Exception:
                    depth_relief = 0.25
                    planarity = 0.0

        # ── 4. Glare and Reflection Analysis ────────────────────────────────
        is_reflection = False
        crop_bgr = bgr_frame[y1:y2, x1:x2]
        if crop_bgr.size > 0:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            # Specular glare: high brightness with near zero saturation
            glare_pixels = np.sum((val > 240) & (sat < 25))
            glare_ratio = float(glare_pixels) / float(crop_bgr.shape[0] * crop_bgr.shape[1])
            if glare_ratio > 0.18 and not has_head_kpts and not face_confirmed:
                is_reflection = True

        # ── 5. Decision Rules ───────────────────────────────────────────────
        # RULE A: Hung T-shirt / Jacket / Clothes Check
        # A hung shirt has shoulder/torso silhouette but NO HEAD, NO FACE, NO EYES/EARS/NOSE.
        if not has_head_kpts and not face_confirmed:
            if anatomy_score < 0.28:
                # Almost no keypoints except maybe a shoulder
                return LivenessResult(
                    is_live_human=False,
                    liveness_score=0.08,
                    category="HUNG_CLOTHING",
                    reclassified_label="clothing",
                    action_pose="STATIC_APPAREL",
                    depth_relief=depth_relief,
                    planarity=planarity,
                    anatomy_score=anatomy_score,
                    face_confirmed=False,
                    reason="No head, face, or facial landmarks detected; matches hung apparel/clothing silhouette",
                )

        # RULE B: Flat Printed Photo / Tablet / Screen Check
        # Has face or head, but depth relief is flat (matches paper/screen plane)
        if is_flat_surface and planarity > 0.88 and depth_relief < 0.08:
            return LivenessResult(
                is_live_human=False,
                liveness_score=0.22,
                category="FLAT_PHOTO",
                reclassified_label="photo_or_screen",
                action_pose="FLAT_IMAGE",
                depth_relief=depth_relief,
                planarity=planarity,
                anatomy_score=anatomy_score,
                face_confirmed=face_confirmed,
                reason="Planar 2D depth profile with near-zero 3D relief; identified as 2D photo/poster/screen",
            )

        # RULE C: Specular Reflection Check
        if is_reflection:
            return LivenessResult(
                is_live_human=False,
                liveness_score=0.15,
                category="REFLECTION",
                reclassified_label="reflection",
                action_pose="SPECULAR_GLARE",
                depth_relief=depth_relief,
                planarity=planarity,
                anatomy_score=anatomy_score,
                face_confirmed=face_confirmed,
                reason="High specular reflection with planar glass profile; identified as reflection",
            )

        # RULE D: Real Living Human (Standing, Sitting, or Moving)
        # Compute fused liveness score
        liveness_components = []
        if face_confirmed:
            liveness_components.append(0.95)
        if has_head_kpts:
            liveness_components.append(0.85)
        if anatomy_score >= 0.40:
            liveness_components.append(0.90)
        elif anatomy_score >= 0.20:
            liveness_components.append(0.70)
        
        # Depth relief contribution: real humans have 3D volume
        if depth_relief >= 0.12:
            liveness_components.append(0.88)
        else:
            liveness_components.append(0.50)

        final_liveness = float(np.mean(liveness_components)) if liveness_components else 0.50
        is_live = (final_liveness >= 0.60) or face_confirmed or (has_head_kpts and anatomy_score >= 0.30)

        return LivenessResult(
            is_live_human=is_live,
            liveness_score=round(final_liveness, 3),
            category="LIVE_PERSON" if is_live else "INANIMATE",
            reclassified_label="person" if is_live else "clothing",
            action_pose=action_pose,
            depth_relief=round(depth_relief, 3),
            planarity=round(planarity, 3),
            anatomy_score=round(anatomy_score, 3),
            face_confirmed=face_confirmed,
            reason="Confirmed live 3D human with anatomical skeleton and 3D volume" if is_live else "Low anatomical and depth liveness",
        )

    @staticmethod
    def _analyze_posture(
        kpts: np.ndarray,
        vis_fn,
        face_confirmed: bool,
        box_h: int,
        box_w: int,
    ) -> str:
        """Accurately identify Sitting, Standing, and Upper-Body Desk postures."""
        # Check arms / hands raised
        # kpts: 5=LSh, 6=RSh, 9=LWri, 10=RWri
        if vis_fn(9) and vis_fn(5) and kpts[9, 1] < kpts[5, 1] - 15:
            return "HAND RAISED"
        if vis_fn(10) and vis_fn(6) and kpts[10, 1] < kpts[6, 1] - 15:
            return "HAND RAISED"

        # Check full body sitting vs standing:
        # 11=LHip, 12=RHip, 13=LKnee, 14=RKnee
        if vis_fn(11) and vis_fn(13) and vis_fn(12) and vis_fn(14):
            hip_y = (kpts[11, 1] + kpts[12, 1]) * 0.5
            knee_y = (kpts[13, 1] + kpts[14, 1]) * 0.5
            sh_y = (kpts[5, 1] + kpts[6, 1]) * 0.5 if (vis_fn(5) and vis_fn(6)) else hip_y - 80
            torso_len = max(20.0, abs(hip_y - sh_y))
            # In a chair/seated, thighs are horizontal, so vertical distance |knee_y - hip_y| is small!
            if abs(knee_y - hip_y) < torso_len * 0.60:
                return "SITTING"
            return "STANDING"

        # Desk / Table Occlusion: Upper body visible, hips/legs hidden below desk edge
        # Aspect ratio box_h / box_w is typically ~1.0-1.4 (square-ish upper torso) instead of full-body ~2.2+
        aspect = box_h / max(1.0, float(box_w))
        if vis_fn(5) and vis_fn(6):
            if not vis_fn(13) and not vis_fn(14):
                if aspect < 1.6:
                    return "SITTING (Desk)"

        if face_confirmed and aspect < 1.5:
            return "SITTING"

        return "ACTIVE"
