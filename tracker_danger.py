"""
Multi-Object Kalman Tracker, Bayesian Belief, Motion & Collision Danger Engine
==============================================================================
Gives the robot smooth 30 FPS spatial awareness without AI box lag:
  - Constant-Velocity 8-State Kalman Filter + Lucas-Kanade Optical Flow propagation
  - Bayesian Log-Odds confidence filtering (eliminates 1-frame noise hallucinations)
  - IoU + Mahalanobis association across AI batches
  - Smooth motion vectors & APPROACHING vs RECEDING radial danger assessment
  - Exposes real-time math telemetry (raw conf, belief %, Kalman velocity, liveness)
"""

from collections import deque
from dataclasses import dataclass, field
import math
import time
import cv2
import numpy as np
from kalman_bayesian import KalmanBoxFilter


LABEL_COLORS: dict[str, tuple[int, int, int]] = {}


def get_label_color(label: str) -> tuple[int, int, int]:
    key = label.lower().strip()
    if key not in LABEL_COLORS:
        h = (abs(hash(key)) * 37) % 180
        hsv = np.array([[[h, 215, 235]]], dtype=np.uint8)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        LABEL_COLORS[key] = tuple(int(c) for c in bgr)
    return LABEL_COLORS[key]


def bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(bgr[2], bgr[1], bgr[0])


def compute_iou(a: list[int], b: list[int]) -> float:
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


def box_zone(cx_norm: float, cy_norm: float) -> str:
    h_zone = "Left" if cx_norm < 0.33 else ("Right" if cx_norm > 0.67 else "Center")
    v_zone = "Top" if cy_norm < 0.33 else ("Bottom" if cy_norm > 0.67 else "Mid")
    if h_zone == "Center" and v_zone == "Mid":
        return "Front-Center"
    return f"{v_zone}-{h_zone}"


@dataclass
class Track:
    track_id: int
    label: str
    raw_label: str
    box: list[int]
    confidence: float
    belief: float
    closeness: float
    zone_depth: str
    est_dist: str
    cx: float
    cy: float
    scale: float
    kalman: KalmanBoxFilter
    vx: float = 0.0
    vy: float = 0.0
    approach_rate: float = 0.0
    lateral_dir: str = "STILL"
    radial_dir: str = "STEADY"
    motion_label: str = "STILL"
    threat: str = "SAFE"
    danger_score: int = 0
    screen_zone: str = "Front-Center"
    pose_action: str = ""
    expression: str = ""
    reid: bool = False
    flow_bridged: bool = False
    is_live_human: bool = True
    liveness_score: float = 1.0
    depth_relief: float = 0.0
    planarity: float = 0.0
    fg_bg_jump: float = 0.0
    liveness_reason: str = ""
    last_seen: float = field(default_factory=time.time)
    last_predict_ts: float = field(default_factory=time.time)
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=48))


class ObjectTracker:
    """Maintains 30 FPS Kalman-predicted tracks, Bayesian belief, and collision danger."""

    def __init__(self, max_missed_frames: int = 12):
        self.next_id = 1
        self.tracks: dict[int, Track] = {}
        self.max_missed = max_missed_frames
        self.last_step_ts = time.time()

    def update(
        self,
        raw_detections: list[dict],
        frame_w: int,
        frame_h: int,
        now: float | None = None,
        bgr_frame: np.ndarray | None = None,
        flow_tracker=None,
        reid_gallery=None,
        is_new_ai_batch: bool = True,
    ) -> tuple[list[dict], dict, list[dict]]:
        """
        Update tracker on every video frame:
          - Always advances Kalman + Optical Flow prediction over dt (smooth 30 FPS boxes!)
          - Runs Hungarian-style IoU+Mahalanobis measurement update ONLY when is_new_ai_batch=True
        """
        if now is None:
            now = time.time()

        dt = max(0.008, min(0.15, now - self.last_step_ts))
        self.last_step_ts = now

        # ── 1. Continuous 30 FPS Kalman + Optical Flow Prediction Step ──────
        for tr in self.tracks.values():
            fdx, fdy = 0.0, 0.0
            if flow_tracker is not None:
                delta_pt = flow_tracker.predict_box_delta(tr.box)
                if delta_pt is not None:
                    fdx, fdy = delta_pt
            tr.kalman.predict(dt, flow_dx=fdx, flow_dy=fdy)
            tr.box = tr.kalman.get_box(frame_w, frame_h)
            tr.cx = (tr.box[0] + tr.box[2]) * 0.5
            tr.cy = (tr.box[1] + tr.box[3]) * 0.5
            tr.scale = math.sqrt(max(1.0, (tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1])))
            tr.screen_zone = box_zone(tr.cx / max(1, frame_w), tr.cy / max(1, frame_h))
            kvx, kvy = tr.kalman.get_velocity()
            tr.vx, tr.vy = kvx, kvy
            tr.last_predict_ts = now

            if not is_new_ai_batch:
                tr.flow_bridged = (abs(fdx) > 0.4 or abs(fdy) > 0.4 or math.hypot(kvx, kvy) > 15.0)
                tr.history.append((now, tr.cx, tr.cy, tr.scale, tr.closeness))
                self._compute_motion(tr, frame_w, frame_h, now)
                self._assess_threat(tr, frame_w, frame_h)

        # Inter-frame fast path: skip redundant stale detection re-matching!
        if not is_new_ai_batch:
            active = [
                self._to_dict(tr, frame_w, frame_h)
                for tr in self.tracks.values()
                if tr.kalman.confirmed and tr.missed <= 6
            ]
            active.sort(key=lambda x: (x["danger_score"], x["closeness"], x["belief"]), reverse=True)
            safety = self._compute_robot_safety(active, frame_w)
            return active, safety, []

        # ── 2. New AI Batch Arrival: Deduplicate & Associate ────────────────
        ordered = sorted(raw_detections, key=lambda d: d["confidence"], reverse=True)
        eyewear = {"spectacles", "sunglasses", "eyeglasses"}
        dets: list[dict] = []
        for d in ordered:
            dl = d["label"].lower()
            is_dup = False
            for k in dets:
                kl = k["label"].lower()
                same_group = (dl == kl) or (dl in eyewear and kl in eyewear)
                if same_group and compute_iou(d["box"], k["box"]) > 0.45:
                    is_dup = True
                    break
            if not is_dup:
                dets.append(d)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        candidates: list[tuple[float, int, int]] = []

        diag = max(1.0, math.hypot(frame_w, frame_h))
        for tid, tr in self.tracks.items():
            for di, d in enumerate(dets):
                iou = compute_iou(tr.box, d["box"])
                dcx = (d["box"][0] + d["box"][2]) * 0.5
                dcy = (d["box"][1] + d["box"][3]) * 0.5
                dist_norm = math.hypot(dcx - tr.cx, dcy - tr.cy) / diag
                mahal = tr.kalman.mahalanobis_distance(d["box"])

                same_cls = tr.label.lower() == d["label"].lower()
                if same_cls and (iou > 0.12 or dist_norm < 0.18 or mahal < 3.5):
                    score = iou * 2.5 + max(0.0, 1.2 - dist_norm * 2.0) - min(1.0, mahal * 0.15)
                    candidates.append((score, tid, di))
                elif iou > 0.52:
                    score = iou * 1.4
                    candidates.append((score, tid, di))

        candidates.sort(reverse=True, key=lambda x: x[0])
        for _, tid, di in candidates:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            self._update_track(self.tracks[tid], dets[di], frame_w, frame_h, now)

        # ── 3. Unmatched Tracks: Decay Belief & Retire Stale/Noise Blips ────
        departed: list[dict] = []
        to_delete: list[int] = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tracks:
                tr.missed += 1
                tr.belief = tr.kalman.update(tr.box, 0.0, is_miss=True)
                tr.flow_bridged = (tr.missed <= 5)
                tr.history.append((now, tr.cx, tr.cy, tr.scale, tr.closeness))
                self._compute_motion(tr, frame_w, frame_h, now)
                self._assess_threat(tr, frame_w, frame_h)

                # Immediately prune unconfirmed 1-frame noise blips after 2 misses
                should_retire = (tr.missed > self.max_missed) or (not tr.kalman.confirmed and tr.missed >= 2)
                if should_retire:
                    if tr.kalman.confirmed:
                        if reid_gallery is not None:
                            reid_gallery.mark_departed(tid)
                        departed.append({
                            "track_id": tid,
                            "label": tr.label,
                            "last_zone": tr.screen_zone,
                            "last_closeness": tr.closeness,
                            "last_motion": tr.motion_label,
                            "time": time.strftime("%H:%M:%S"),
                        })
                    to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        # ── 4. Spawn New Tracks & Refresh Re-ID Prototypes ──────────────────
        for di, d in enumerate(dets):
            if di in matched_dets:
                continue
            tr = self._create_track(d, frame_w, frame_h, now)
            if reid_gallery is not None and bgr_frame is not None:
                old_id, _ = reid_gallery.match_returning_track(bgr_frame, tr.box, tr.label)
                if old_id is not None:
                    tr.reid = True
            self.tracks[tr.track_id] = tr

        if reid_gallery is not None and bgr_frame is not None:
            for tid, tr in self.tracks.items():
                if tr.missed == 0 and tr.kalman.confirmed:
                    reid_gallery.register(tid, tr.label, bgr_frame, tr.box, tr.confidence)

        active = [
            self._to_dict(tr, frame_w, frame_h)
            for tr in self.tracks.values()
            if tr.kalman.confirmed and (tr.missed == 0 or tr.missed <= 5)
        ]
        active.sort(key=lambda x: (x["danger_score"], x["closeness"], x["belief"]), reverse=True)
        safety = self._compute_robot_safety(active, frame_w)
        return active, safety, departed

    def _create_track(self, d: dict, frame_w: int, frame_h: int, now: float) -> Track:
        x1, y1, x2, y2 = d["box"]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        area = max(1.0, (x2 - x1) * (y2 - y1))
        scale = math.sqrt(area)
        closeness = float(d.get("closeness", 0.0))
        conf = float(d["confidence"])
        kf = KalmanBoxFilter([x1, y1, x2, y2], initial_conf=conf)

        tr = Track(
            track_id=self.next_id,
            label=d["label"],
            raw_label=d.get("raw_label", d["label"]),
            box=kf.get_box(frame_w, frame_h),
            confidence=conf,
            belief=kf.get_belief_prob(),
            closeness=closeness,
            zone_depth=d.get("zone", "UNKNOWN"),
            est_dist=d.get("est_dist", "?"),
            cx=cx,
            cy=cy,
            scale=scale,
            kalman=kf,
            screen_zone=box_zone(cx / max(1, frame_w), cy / max(1, frame_h)),
            pose_action=d.get("pose_action", ""),
            expression=d.get("expression", ""),
            reid=bool(d.get("reid", False)),
            is_live_human=bool(d.get("is_live_human", True)),
            liveness_score=float(d.get("liveness_score", 1.0)),
            depth_relief=float(d.get("depth_relief", 0.0)),
            planarity=float(d.get("planarity", 0.0)),
            fg_bg_jump=float(d.get("fg_bg_jump", 0.0)),
            liveness_reason=str(d.get("liveness_reason", "")),
            last_seen=now,
            last_predict_ts=now,
        )
        tr.history.append((now, cx, cy, scale, closeness))
        self.next_id += 1
        self._assess_threat(tr, frame_w, frame_h)
        return tr

    def _update_track(self, tr: Track, d: dict, frame_w: int, frame_h: int, now: float) -> None:
        raw_conf = float(d["confidence"])
        tr.belief = tr.kalman.update(d["box"], raw_conf, is_miss=False)
        tr.box = tr.kalman.get_box(frame_w, frame_h)
        tr.cx = (tr.box[0] + tr.box[2]) * 0.5
        tr.cy = (tr.box[1] + tr.box[3]) * 0.5
        tr.scale = math.sqrt(max(1.0, (tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1])))
        kvx, kvy = tr.kalman.get_velocity()
        tr.vx, tr.vy = kvx, kvy

        new_close = float(d.get("closeness", tr.closeness))
        tr.closeness = 0.40 * new_close + 0.60 * tr.closeness
        tr.label = d["label"]
        tr.raw_label = d.get("raw_label", d["label"])
        tr.confidence = raw_conf
        tr.zone_depth = d.get("zone", tr.zone_depth)
        tr.est_dist = d.get("est_dist", tr.est_dist)
        tr.screen_zone = box_zone(tr.cx / max(1, frame_w), tr.cy / max(1, frame_h))
        if d.get("pose_action"):
            tr.pose_action = d["pose_action"]
        if d.get("expression"):
            tr.expression = d["expression"]
        if d.get("reid"):
            tr.reid = True

        # Smooth liveness hysteresis
        if "liveness_score" in d:
            tr.liveness_score = 0.65 * float(d["liveness_score"]) + 0.35 * tr.liveness_score
            tr.is_live_human = bool(d.get("is_live_human", True))
            tr.depth_relief = float(d.get("depth_relief", tr.depth_relief))
            tr.planarity = float(d.get("planarity", tr.planarity))
            tr.fg_bg_jump = float(d.get("fg_bg_jump", tr.fg_bg_jump))
            tr.liveness_reason = str(d.get("liveness_reason", tr.liveness_reason))

        tr.flow_bridged = False
        tr.last_seen = now
        tr.missed = 0
        tr.history.append((now, tr.cx, tr.cy, tr.scale, tr.closeness))

        self._compute_motion(tr, frame_w, frame_h, now)
        self._assess_threat(tr, frame_w, frame_h)

    def _compute_motion(self, tr: Track, frame_w: int, frame_h: int, now: float) -> None:
        if len(tr.history) < 3:
            return

        ref = tr.history[0]
        for sample in tr.history:
            if now - sample[0] >= 0.28:
                ref = sample
            else:
                break

        dt = max(0.08, now - ref[0])
        vx_hist = (tr.cx - ref[1]) / dt
        vy_hist = (tr.cy - ref[2]) / dt
        # Blend Kalman velocity with historical window velocity
        tr.vx = 0.55 * tr.vx + 0.45 * vx_hist
        tr.vy = 0.55 * tr.vy + 0.45 * vy_hist

        norm_vx = tr.vx / max(1, frame_w)
        norm_vy = tr.vy / max(1, frame_h)
        speed_norm = math.hypot(norm_vx, norm_vy)

        if speed_norm < 0.045:
            tr.lateral_dir = "STILL"
        elif abs(norm_vx) >= abs(norm_vy) * 1.15:
            tr.lateral_dir = "RIGHT" if norm_vx > 0 else "LEFT"
        elif abs(norm_vy) >= abs(norm_vx) * 1.15:
            tr.lateral_dir = "DOWN" if norm_vy > 0 else "UP"
        else:
            h_dir = "RIGHT" if norm_vx > 0 else "LEFT"
            v_dir = "DOWN" if norm_vy > 0 else "UP"
            tr.lateral_dir = f"{v_dir}-{h_dir}"

        ref_scale = max(1.0, ref[3])
        scale_rate = ((tr.scale - ref_scale) / ref_scale) / dt
        close_rate = (tr.closeness - ref[4]) / dt
        tr.approach_rate = round(scale_rate * 100.0 + close_rate * 0.8, 1)

        if (scale_rate > 0.14 and close_rate > -2.0) or (close_rate > 9.0 and scale_rate > 0.03):
            tr.radial_dir = "APPROACHING"
        elif (scale_rate < -0.14 and close_rate < 2.0) or (close_rate < -9.0 and scale_rate < -0.03):
            tr.radial_dir = "RECEDING"
        else:
            tr.radial_dir = "STEADY"

        if tr.radial_dir == "APPROACHING":
            tr.motion_label = "APPROACHING" if tr.lateral_dir == "STILL" else f"APPROACHING {tr.lateral_dir}"
        elif tr.radial_dir == "RECEDING":
            tr.motion_label = "GOING AWAY" if tr.lateral_dir == "STILL" else f"AWAY {tr.lateral_dir}"
        else:
            tr.motion_label = f"MOVING {tr.lateral_dir}" if tr.lateral_dir != "STILL" else "STILL"

    def _assess_threat(self, tr: Track, frame_w: int, frame_h: int) -> None:
        x1, y1, x2, y2 = tr.box
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, frame_w * frame_h))
        cx_norm = tr.cx / max(1, frame_w)
        in_corridor = 0.18 <= cx_norm <= 0.82
        is_human = tr.label.lower() == "person"

        score = 0.0
        if tr.closeness >= 50:
            score += (tr.closeness - 45) * 0.85
        if tr.radial_dir == "APPROACHING":
            score += 36.0 + min(30.0, max(0.0, tr.approach_rate) * 0.6)
        elif tr.lateral_dir != "STILL" and tr.closeness >= 65 and in_corridor:
            score += 18.0
        if in_corridor:
            score += 12.0
        if area_ratio >= 0.25:
            score += 16.0
        if is_human and (tr.radial_dir == "APPROACHING" or tr.closeness >= 75):
            score += 10.0
        if tr.radial_dir == "RECEDING":
            score *= 0.45

        tr.danger_score = int(np.clip(score, 0, 100))

        stable_track = len(tr.history) >= 5
        meaningful_size = area_ratio >= 0.035 and (0.08 <= cx_norm <= 0.92) and tr.closeness >= 36
        if stable_track and meaningful_size and (
            (tr.radial_dir == "APPROACHING" and (tr.closeness >= 48 or area_ratio >= 0.16) and in_corridor)
            or (tr.radial_dir == "APPROACHING" and tr.closeness >= 65)
            or (tr.danger_score >= 78 and in_corridor and area_ratio >= 0.22)
        ):
            tr.threat = "DANGER"
        elif stable_track and meaningful_size and (tr.danger_score >= 48 or (tr.radial_dir == "APPROACHING" and tr.closeness >= 36)):
            tr.threat = "CAUTION"
        else:
            tr.threat = "SAFE"

    @staticmethod
    def _compute_robot_safety(active: list[dict], frame_w: int) -> dict:
        if not active:
            return {
                "level": "SAFE",
                "headline": "PATH CLEAR — No obstacles detected",
                "steering": "FORWARD OK",
                "closest_dist": None,
                "danger_count": 0,
                "caution_count": 0,
            }

        dangers = [d for d in active if d["threat"] == "DANGER"]
        cautions = [d for d in active if d["threat"] == "CAUTION"]
        closest = max(active, key=lambda d: d["closeness"])

        left_blocked = any(d["cx_norm"] < 0.38 and (d["closeness"] >= 62 or d["threat"] != "SAFE") for d in active)
        center_blocked = any(0.28 <= d["cx_norm"] <= 0.72 and (d["closeness"] >= 60 or d["threat"] != "SAFE") for d in active)
        right_blocked = any(d["cx_norm"] > 0.62 and (d["closeness"] >= 62 or d["threat"] != "SAFE") for d in active)

        if dangers:
            top = dangers[0]
            if center_blocked:
                if not left_blocked:
                    steer = "STEER LEFT"
                elif not right_blocked:
                    steer = "STEER RIGHT"
                else:
                    steer = "STOP / REVERSE"
            else:
                steer = "HOLD / YIELD"
            return {
                "level": "DANGER",
                "headline": f"DANGER: {top['label']} #{top['track_id']} {top['motion']} ({int(top['closeness'])}% close)",
                "steering": steer,
                "closest_dist": top["est_dist"],
                "danger_count": len(dangers),
                "caution_count": len(cautions),
            }

        if cautions:
            top = cautions[0]
            if center_blocked and not left_blocked:
                steer = "VEER LEFT"
            elif center_blocked and not right_blocked:
                steer = "VEER RIGHT"
            else:
                steer = "SLOW DOWN"
            return {
                "level": "CAUTION",
                "headline": f"CAUTION: {top['label']} #{top['track_id']} {top['motion']} ({top['est_dist']})",
                "steering": steer,
                "closest_dist": top["est_dist"],
                "danger_count": 0,
                "caution_count": len(cautions),
            }

        return {
            "level": "SAFE",
            "headline": f"PATH CLEAR — Closest: {closest['label']} ({closest['est_dist']})",
            "steering": "FORWARD OK",
            "closest_dist": closest["est_dist"],
            "danger_count": 0,
            "caution_count": 0,
        }

    def _to_dict(self, tr: Track, frame_w: int, frame_h: int) -> dict:
        base_color = get_label_color(tr.label)
        if tr.threat == "DANGER":
            disp_color = (40, 40, 255)
        elif tr.threat == "CAUTION":
            disp_color = (0, 185, 255)
        else:
            disp_color = base_color

        return {
            "track_id": tr.track_id,
            "label": tr.label,
            "raw_label": tr.raw_label,
            "confidence": round(tr.confidence, 3),
            "belief": round(tr.belief, 3),
            "confirmed": tr.kalman.confirmed,
            "box": tr.box,
            "color": bgr_to_hex(disp_color),
            "closeness": round(tr.closeness, 1),
            "zone": tr.zone_depth,
            "est_dist": tr.est_dist,
            "screen_zone": tr.screen_zone,
            "lateral_dir": tr.lateral_dir,
            "radial_dir": tr.radial_dir,
            "motion": tr.motion_label,
            "vx": round(tr.vx, 1),
            "vy": round(tr.vy, 1),
            "cx_norm": round(tr.cx / max(1, frame_w), 3),
            "cy_norm": round(tr.cy / max(1, frame_h), 3),
            "threat": tr.threat,
            "danger_score": tr.danger_score,
            "pose_action": tr.pose_action,
            "expression": tr.expression,
            "reid": tr.reid,
            "flow_bridged": tr.flow_bridged,
            "is_live_human": tr.is_live_human,
            "liveness_score": round(tr.liveness_score, 3),
            "depth_relief": round(tr.depth_relief, 3),
            "planarity": round(tr.planarity, 3),
            "fg_bg_jump": round(tr.fg_bg_jump, 3),
            "liveness_reason": tr.liveness_reason,
        }


def draw_tracked_overlay(frame: np.ndarray, detections: list[dict], safety: dict, pulse_on: bool = True) -> None:
    """Draw crisp bounding rectangles, calibrated probability+belief, and motion arrows."""
    h, w = frame.shape[:2]
    used_label_rects: list[tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    top_margin = 40 if safety.get("level") in ("DANGER", "CAUTION") else 0

    for d in detections:
        x1, y1, x2, y2 = d["box"]
        threat = d["threat"]
        label = d["label"]
        conf = d.get("belief", d["confidence"])
        closeness = int(round(d["closeness"]))

        if threat == "DANGER":
            color = (35, 35, 255) if pulse_on else (80, 80, 255)
            thickness = 3
        elif threat == "CAUTION":
            color = (0, 180, 255)
            thickness = 2
        else:
            color = get_label_color(label)
            thickness = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        reid_tag = " [Re-ID]" if d.get("reid") else (" [KF+Flow]" if d.get("flow_bridged") else "")
        human_extra = ""
        if label.lower() == "person":
            parts = [p for p in (d.get("expression"), d.get("pose_action")) if p and p not in ("ACTIVE", "Neutral")]
            if not parts and d.get("expression"):
                parts = [d["expression"]]
            if parts:
                human_extra = " | " + " · ".join(parts[:2])

        if threat == "DANGER":
            tag = f"DANGER! {label} #{d['track_id']} {conf:.0%} | {d['est_dist']} APPROACHING"
        elif d["radial_dir"] == "APPROACHING":
            tag = f"{label} #{d['track_id']} {conf:.0%}{reid_tag} | {d['est_dist']} -> YOU"
        elif d["lateral_dir"] != "STILL":
            tag = f"{label} #{d['track_id']} {conf:.0%}{reid_tag} | {closeness}% {d['lateral_dir']}{human_extra}"
        else:
            tag = f"{label} {conf:.0%}{reid_tag} | {d['est_dist']} ({closeness}%){human_extra}"

        fs, th = 0.54, 2
        (tw, tht), _ = cv2.getTextSize(tag, font, fs, th)
        pad_x, pad_y = 6, 5
        bw = min(w, tw + pad_x * 2)
        bh = tht + pad_y * 2

        lx1 = max(0, min(x1, w - bw))
        ly2 = y1 if y1 - bh >= top_margin else min(h, y1 + bh)
        ly1 = ly2 - bh

        for _ in range(5):
            overlap = any(
                not (lx1 + bw <= ux1 or lx1 >= ux2 or ly2 <= uy1 or ly1 >= uy2)
                for ux1, uy1, ux2, uy2 in used_label_rects
            )
            if not overlap:
                break
            if ly2 + bh + 4 <= h:
                ly1 += bh + 4
                ly2 += bh + 4
            else:
                break

        used_label_rects.append((lx1, ly1, lx1 + bw, ly2))
        cv2.rectangle(frame, (lx1, ly1), (lx1 + bw, ly2), color, -1)

        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        txt_color = (15, 15, 20) if lum > 155 else (255, 255, 255)
        cv2.putText(frame, tag, (lx1 + pad_x, ly2 - pad_y), font, fs, txt_color, th, cv2.LINE_AA)

        vx, vy = d["vx"], d["vy"]
        speed = math.hypot(vx, vy)
        if speed > 35.0:
            cx = int((x1 + x2) * 0.5)
            cy = int((y1 + y2) * 0.5)
            scale_px = min(70.0, speed * 0.28)
            ex = int(np.clip(cx + (vx / speed) * scale_px, 0, w - 1))
            ey = int(np.clip(cy + (vy / speed) * scale_px, 0, h - 1))
            cv2.arrowedLine(frame, (cx, cy), (ex, ey), color, 3, cv2.LINE_AA, tipLength=0.35)

    level = safety.get("level", "SAFE")
    if level == "DANGER":
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), (20, 20, 220), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        banner = f"!! {safety['headline']}  [{safety['steering']}]"
        cv2.putText(frame, banner, (12, 26), font, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    elif level == "CAUTION":
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (0, 140, 230), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        banner = f"{safety['headline']}  [{safety['steering']}]"
        cv2.putText(frame, banner, (12, 23), font, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
