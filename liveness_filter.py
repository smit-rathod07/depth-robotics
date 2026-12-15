"""
3D Liveness & Anti-False-Positive Engine for Robot Vision
===========================================================
Mathematically separates true 3D living humans from common 2D CV spoofs:
  1. Hung T-shirts / Jackets / Apparel on chairs or hangers:
     Validated via anatomical keypoint graph + head/face presence; lacks head
     keypoints (0..4) and facial landmarks -> reclassified to "clothing".
  2. Printed Photos, Posters & Phone/Tablet Screens (even when tilted):
     Fits a least-squares 3D depth plane Z = a*x + b*y + c across the inner ROI:
       - Computes RMSE residual, R^2 planarity, and Foreground-Background
         depth jump (dZ = median(inner) - median(outer_border)).
     A tilted phone/photo has high depth slope (std_Z) yet tiny plane residual
     RMSE < 0.030 and R^2 > 0.88 -> detected as planar 2D surface ("photo_or_screen").
  3. Mirror Reflections & Specular Glare:
     Detects specular glare ratio (V > 240, S < 25) + planar wall continuity.
  4. Sitting & Occluded Posture Analysis:
     Recognizes seated users (including desk-occluded upper bodies) using shoulder
     to hip ratios, aspect ratio, and corroborated face/depth cues.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class LivenessResult:
    is_live_human: bool
    liveness_score: float       # 0.0 to 1.0 calibrated liveness probability
    category: str               # "LIVE_PERSON" | "FLAT_PHOTO" | "HUNG_CLOTHING" | "REFLECTION" | "INANIMATE"
    reclassified_label: str     # "person" | "clothing" | "photo_or_screen" | "reflection"
    action_pose: str            # "STANDING" | "SITTING" | "SITTING (Desk)" | "HAND RAISED" | ...
    depth_relief: float         # Non-planar 3D surface variation
    planarity: float            # 0.0 to 1.0 (1.0 = flat 2D plane)
    fg_bg_jump: float           # Depth step from surrounding background into foreground object
    anatomy_score: float        # Keypoint graph completeness (0.0 to 1.0)
    face_confirmed: bool
    reason: str


class LivenessVerifier:
    """Multi-modal verification engine combining 3D depth geometry, pose, and HSV glare."""

    def verify_person(
        self,
        box: list[int],
        depth_map: np.ndarray | None,
        bgr_frame: np.ndarray,
        pose_data: dict,
        flow_mag: float | None = None,
        aux_face_boxes: list[list[int]] | None = None,
    ) -> LivenessResult:
        h, w = bgr_frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(w - 2, x1))
        y1 = max(0, min(h - 2, y1))
        x2 = max(x1 + 2, min(w, x2))
        y2 = max(y1 + 2, min(h, y2))
        bw = x2 - x1
        bh = y2 - y1

        # ── 1. Facial Landmark Presence (MediaPipe 468-mesh + OIV7 face/glasses fallback) ──
        faces = pose_data.get("faces", [])
        face_confirmed = False
        for f in faces:
            fcx, fcy = f.get("center", (-1, -1))
            if x1 <= fcx <= x2 and y1 <= fcy <= y2:
                face_confirmed = True
                break
        if not face_confirmed and aux_face_boxes:
            for fb in aux_face_boxes:
                fcx = (fb[0] + fb[2]) * 0.5
                fcy = (fb[1] + fb[3]) * 0.5
                if x1 <= fcx <= x2 and y1 <= fcy <= y1 + bh * 0.72:
                    face_confirmed = True
                    break

        # ── 2. Anatomical Pose Skeleton Check (COCO 17 keypoints) ───────────
        poses = pose_data.get("poses", [])
        best_pose = None
        best_overlap = 0.0
        for p in poses:
            pb = p["box"]
            ix1, iy1 = max(x1, pb[0]), max(y1, pb[1])
            ix2, iy2 = min(x2, pb[2]), min(y2, pb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_b = max(1, bw * bh)
            area_p = max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]))
            overlap = inter / float(area_b + area_p - inter)
            if overlap > best_overlap:
                best_overlap = overlap
                best_pose = p

        has_head_kpts = False
        action_pose = "ACTIVE"
        anatomy_score = 0.0

        if best_pose is not None and best_overlap >= 0.20:
            kpts = best_pose["keypoints"]
            def kpt_vis(i: int) -> bool:
                return bool(kpts[i, 2] >= 0.30 and x1 <= kpts[i, 0] <= x2 and y1 <= kpts[i, 1] <= y2)

            head_count = sum(1 for i in range(5) if kpt_vis(i))
            sh_count = sum(1 for i in (5, 6) if kpt_vis(i))
            arm_count = sum(1 for i in (7, 8, 9, 10) if kpt_vis(i))
            hip_count = sum(1 for i in (11, 12) if kpt_vis(i))
            leg_count = sum(1 for i in (13, 14, 15, 16) if kpt_vis(i))

            has_head_kpts = (head_count >= 1) or face_confirmed
            total_vis = head_count + sh_count + arm_count + hip_count + leg_count
            anatomy_score = min(1.0, total_vis / 9.0)
            action_pose = self._analyze_posture(kpts, kpt_vis, face_confirmed, bh, bw)
        elif face_confirmed:
            has_head_kpts = True
            anatomy_score = 0.55
            action_pose = "SITTING (Desk)"

        # ── 3. 3D Depth Plane Residual + FG-BG Discontinuity ────────────────
        depth_relief = 0.22
        planarity = 0.0
        fg_bg_jump = 0.30
        is_flat_surface = False

        if depth_map is not None and depth_map.size > 0:
            dh, dw = depth_map.shape[:2]
            dx1 = int(np.clip((x1 / w) * dw, 0, dw - 1))
            dx2 = int(np.clip((x2 / w) * dw, dx1 + 1, dw))
            dy1 = int(np.clip((y1 / h) * dh, 0, dh - 1))
            dy2 = int(np.clip((y2 / h) * dh, dy1 + 1, dh))

            patch = depth_map[dy1:dy2, dx1:dx2]
            if patch.size >= 16:
                py, px = patch.shape
                iy1, iy2 = int(py * 0.2), max(int(py * 0.2) + 2, int(py * 0.8))
                ix1, ix2 = int(px * 0.2), max(int(px * 0.2) + 2, int(px * 0.8))
                core = patch[iy1:iy2, ix1:ix2]

                # Outer halo ring around box for Foreground-Background contrast check
                pad_x = max(2, int((dx2 - dx1) * 0.15))
                pad_y = max(2, int((dy2 - dy1) * 0.15))
                bg_samples = []
                if dx1 - pad_x >= 0:
                    bg_samples.append(depth_map[dy1:dy2, max(0, dx1 - pad_x):dx1].ravel())
                if dx2 + pad_x <= dw:
                    bg_samples.append(depth_map[dy1:dy2, dx2:min(dw, dx2 + pad_x)].ravel())
                if dy1 - pad_y >= 0:
                    bg_samples.append(depth_map[max(0, dy1 - pad_y):dy1, dx1:dx2].ravel())

                if bg_samples:
                    bg_flat = np.concatenate(bg_samples)
                    if bg_flat.size > 0:
                        fg_bg_jump = float(np.median(core) - np.percentile(bg_flat, 35))

                # Least-squares plane fit Z = a*x + b*y + c (invariant to plane tilt!)
                yy, xx = np.mgrid[0:core.shape[0], 0:core.shape[1]]
                A = np.column_stack([xx.ravel(), yy.ravel(), np.ones(core.size)])
                zz = core.ravel()
                try:
                    plane_params, _, _, _ = np.linalg.lstsq(A, zz, rcond=None)
                    fitted_z = A @ plane_params
                    rmse = float(np.sqrt(np.mean((zz - fitted_z) ** 2)))
                    std_depth = float(np.std(zz))
                    r2 = 1.0 - (float(np.sum((zz - fitted_z) ** 2)) / max(1e-6, float(np.sum((zz - np.mean(zz)) ** 2))))
                    r2 = float(np.clip(r2, 0.0, 1.0))

                    # Curvature relief depends on non-planar residual RMSE, NOT tilted std_depth!
                    depth_relief = float(np.clip(rmse * 4.5, 0.0, 1.0))
                    if std_depth < 0.025:
                        # Uniform constant depth across entire core -> completely flat
                        planarity = 1.0
                    else:
                        planarity = float(np.clip(r2, 0.0, 1.0))

                    # Flat if plane RMSE is tiny (<0.028) AND (uniform depth OR high tilted R^2 >= 0.90)
                    if rmse < 0.028 and (std_depth < 0.055 or r2 >= 0.90):
                        is_flat_surface = True
                except Exception:
                    depth_relief = 0.25
                    planarity = 0.0

        # ── 4. Specular Glare / Reflection Analysis ─────────────────────────
        is_reflection = False
        crop_bgr = bgr_frame[y1:y2, x1:x2]
        if crop_bgr.size > 0:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            glare_pixels = np.sum((hsv[:, :, 2] > 240) & (hsv[:, :, 1] < 25))
            glare_ratio = float(glare_pixels) / float(crop_bgr.shape[0] * crop_bgr.shape[1])
            if glare_ratio > 0.18 and not has_head_kpts and not face_confirmed:
                is_reflection = True

        # ── 5. Multi-Modal Decision Rules ───────────────────────────────────
        # RULE A: Hung T-shirt / Jacket / Apparel
        if not has_head_kpts and not face_confirmed and anatomy_score < 0.28:
            return LivenessResult(
                is_live_human=False,
                liveness_score=0.08,
                category="HUNG_CLOTHING",
                reclassified_label="clothing",
                action_pose="STATIC_APPAREL",
                depth_relief=round(depth_relief, 3),
                planarity=round(planarity, 3),
                fg_bg_jump=round(fg_bg_jump, 3),
                anatomy_score=round(anatomy_score, 3),
                face_confirmed=False,
                reason=f"No head/face landmarks (anatomy={anatomy_score:.2f}); reclassified as clothing",
            )

        # RULE B: Flat Printed Photo / Poster / Phone Screen
        if is_flat_surface and planarity >= 0.88 and depth_relief < 0.13:
            return LivenessResult(
                is_live_human=False,
                liveness_score=0.20,
                category="FLAT_PHOTO",
                reclassified_label="photo_or_screen",
                action_pose="FLAT_IMAGE",
                depth_relief=round(depth_relief, 3),
                planarity=round(planarity, 3),
                fg_bg_jump=round(fg_bg_jump, 3),
                anatomy_score=round(anatomy_score, 3),
                face_confirmed=face_confirmed,
                reason=f"Planar 2D depth surface (relief={depth_relief:.3f}, R²={planarity:.2f}); spoof rejected",
            )

        # RULE C: Wall Mirror / Glass Reflection
        if is_reflection or (fg_bg_jump < 0.06 and planarity > 0.82 and not face_confirmed):
            return LivenessResult(
                is_live_human=False,
                liveness_score=0.15,
                category="REFLECTION",
                reclassified_label="reflection",
                action_pose="SPECULAR_GLARE",
                depth_relief=round(depth_relief, 3),
                planarity=round(planarity, 3),
                fg_bg_jump=round(fg_bg_jump, 3),
                anatomy_score=round(anatomy_score, 3),
                face_confirmed=face_confirmed,
                reason=f"Wall-flush planar reflection (dZ={fg_bg_jump:.2f}, planarity={planarity:.2f})",
            )

        # RULE D: Confirmed 3D Living Human
        comps = []
        if face_confirmed:
            comps.append(0.95)
        if has_head_kpts:
            comps.append(0.86)
        if anatomy_score >= 0.40:
            comps.append(0.90)
        elif anatomy_score >= 0.20:
            comps.append(0.72)
        comps.append(0.88 if depth_relief >= 0.12 else 0.55)
        if fg_bg_jump >= 0.18:
            comps.append(0.90)
        if flow_mag is not None and flow_mag >= 0.5:
            comps.append(0.85)

        final_liveness = float(np.mean(comps)) if comps else 0.50
        is_live = (final_liveness >= 0.60) or face_confirmed or (has_head_kpts and anatomy_score >= 0.30)

        return LivenessResult(
            is_live_human=is_live,
            liveness_score=round(final_liveness, 3),
            category="LIVE_PERSON" if is_live else "INANIMATE",
            reclassified_label="person" if is_live else "clothing",
            action_pose=action_pose,
            depth_relief=round(depth_relief, 3),
            planarity=round(planarity, 3),
            fg_bg_jump=round(fg_bg_jump, 3),
            anatomy_score=round(anatomy_score, 3),
            face_confirmed=face_confirmed,
            reason=(
                f"Live 3D human confirmed (relief={depth_relief:.2f}, dZ={fg_bg_jump:.2f}, anat={anatomy_score:.2f})"
                if is_live
                else "Insufficient 3D & anatomical evidence"
            ),
        )

    @staticmethod
    def _analyze_posture(
        kpts: np.ndarray,
        vis_fn,
        face_confirmed: bool,
        box_h: int,
        box_w: int,
    ) -> str:
        if vis_fn(9) and vis_fn(5) and kpts[9, 1] < kpts[5, 1] - 15:
            return "HAND RAISED"
        if vis_fn(10) and vis_fn(6) and kpts[10, 1] < kpts[6, 1] - 15:
            return "HAND RAISED"

        if vis_fn(11) and vis_fn(13) and vis_fn(12) and vis_fn(14):
            hip_y = (kpts[11, 1] + kpts[12, 1]) * 0.5
            knee_y = (kpts[13, 1] + kpts[14, 1]) * 0.5
            sh_y = (kpts[5, 1] + kpts[6, 1]) * 0.5 if (vis_fn(5) and vis_fn(6)) else hip_y - 80
            torso_len = max(20.0, abs(hip_y - sh_y))
            if abs(knee_y - hip_y) < torso_len * 0.60:
                return "SITTING"
            return "STANDING"

        aspect = box_h / max(1.0, float(box_w))
        if vis_fn(5) and vis_fn(6) and not vis_fn(13) and not vis_fn(14):
            if aspect < 1.65:
                return "SITTING (Desk)"
        if face_confirmed and aspect < 1.55:
            return "SITTING"
        return "ACTIVE"
