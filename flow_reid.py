"""
Optical Flow Tracker & Visual Re-Identification (Re-ID) Gallery
================================================================
1. OpticalFlowTracker (Lucas-Kanade Pyramid LK):
   - Tracks visual corner features across frames as objects or the camera move
   - Separates background camera ego-motion from foreground object motion
   - Bridges brief YOLO detection drops during fast motion blur (1-5 frames)
2. VisualReIDGallery:
   - Extracts HSV appearance + aspect-ratio signatures for remembered objects
   - Re-identifies objects that leave the camera view and come back later,
     recovering borderline low-confidence detections during motion/re-entry
"""

import math
import time
import cv2
import numpy as np


class OpticalFlowTracker:
    """Fast Lucas-Kanade optical flow on 640px-wide grayscale frames."""

    def __init__(self, flow_width: int = 640, max_corners: int = 120):
        self.flow_w = flow_width
        self.feature_params = {
            "maxCorners": max_corners,
            "qualityLevel": 0.02,
            "minDistance": 18,
            "blockSize": 7,
        }
        self.lk_params = {
            "winSize": (19, 19),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        }
        self.prev_gray: np.ndarray | None = None
        self.prev_pts: np.ndarray | None = None
        self.flow_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.cam_dx: float = 0.0
        self.cam_dy: float = 0.0
        self.camera_moving: bool = False

    def update(self, bgr_frame: np.ndarray, active_boxes: list[list[int]] | None = None) -> dict:
        """
        Update optical flow from previous frame to current frame.
        Returns summary dict with flow point count & camera motion state.
        """
        h, w = bgr_frame.shape[:2]
        scale = self.flow_w / float(max(1, w))
        fh = max(1, int(round(h * scale)))
        small = cv2.resize(bgr_frame, (self.flow_w, fh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            fresh = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
            self.prev_gray = gray
            self.prev_pts = fresh
            self.flow_pairs = []
            return {"points": 0, "camera_moving": False, "cam_dx": 0.0, "cam_dy": 0.0}

        if self.prev_pts is None or len(self.prev_pts) < 35:
            fresh = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
            if fresh is not None:
                self.prev_pts = fresh if self.prev_pts is None else np.vstack([self.prev_pts, fresh])[:140]

        pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        bg_dxs: list[float] = []
        bg_dys: list[float] = []
        good_next_pts = []

        if self.prev_pts is not None and len(self.prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_pts, None, **self.lk_params
            )
            if next_pts is not None and status is not None:
                st = status.flatten() == 1
                good_new = next_pts[st]
                good_old = self.prev_pts[st]
                inv_s = 1.0 / scale
                boxes = active_boxes or []

                for n_pt, o_pt in zip(good_new, good_old):
                    nx_s, ny_s = n_pt.ravel()[:2]
                    ox_s, oy_s = o_pt.ravel()[:2]
                    nx, ny = float(nx_s) * inv_s, float(ny_s) * inv_s
                    ox, oy = float(ox_s) * inv_s, float(oy_s) * inv_s
                    if math.hypot(nx - ox, ny - oy) > w * 0.15:
                        continue  # reject outlier match
                    pairs.append(((ox, oy), (nx, ny)))
                    good_next_pts.append([float(nx_s), float(ny_s)])

                    inside_box = any(b[0] <= nx <= b[2] and b[1] <= ny <= b[3] for b in boxes)
                    if not inside_box:
                        bg_dxs.append(nx - ox)
                        bg_dys.append(ny - oy)

        self.flow_pairs = pairs
        self.prev_gray = gray
        self.prev_pts = np.array(good_next_pts, dtype=np.float32).reshape(-1, 1, 2) if good_next_pts else None

        if len(bg_dxs) >= 6:
            self.cam_dx = float(np.median(bg_dxs))
            self.cam_dy = float(np.median(bg_dys))
        else:
            self.cam_dx = 0.0
            self.cam_dy = 0.0

        self.camera_moving = math.hypot(self.cam_dx, self.cam_dy) > 3.0
        return {
            "points": len(self.flow_pairs),
            "camera_moving": self.camera_moving,
            "cam_dx": round(self.cam_dx, 1),
            "cam_dy": round(self.cam_dy, 1),
        }

    def predict_box_delta(self, box: list[int]) -> tuple[float, float] | None:
        """Return median optical flow displacement (dx, dy) inside bounding box."""
        x1, y1, x2, y2 = box
        dxs = []
        dys = []
        for (ox, oy), (nx, ny) in self.flow_pairs:
            if x1 <= ox <= x2 and y1 <= oy <= y2:
                dxs.append(nx - ox)
                dys.append(ny - oy)

        if len(dxs) >= 3:
            return float(np.median(dxs)), float(np.median(dys))
        if self.camera_moving:
            return self.cam_dx, self.cam_dy
        return None

    def predict_box_shift(self, box: list[int], frame_w: int, frame_h: int) -> list[int] | None:
        """Estimate shifted bounding box using optical flow points inside it (for missed YOLO frames)."""
        delta = self.predict_box_delta(box)
        if delta is None:
            return None
        dx, dy = delta
        x1, y1, x2, y2 = box
        nx1 = int(np.clip(x1 + dx, 0, frame_w - 2))
        ny1 = int(np.clip(y1 + dy, 0, frame_h - 2))
        nx2 = int(np.clip(x2 + dx, nx1 + 2, frame_w))
        ny2 = int(np.clip(y2 + dy, ny1 + 2, frame_h))
        return [nx1, ny1, nx2, ny2]

    def draw_overlay(self, frame: np.ndarray, show_points: bool = True) -> None:
        """Draw crisp, non-cluttering optical flow vectors on moving points."""
        if not show_points:
            return
        for (ox, oy), (nx, ny) in self.flow_pairs:
            px, py = int(round(ox)), int(round(oy))
            cx, cy = int(round(nx)), int(round(ny))
            mag = math.hypot(nx - ox, ny - oy)
            if mag >= 1.8:
                cv2.line(frame, (px, py), (cx, cy), (80, 255, 160), 2, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 3, (0, 220, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (cx, cy), 2, (120, 210, 140), -1, cv2.LINE_AA)


class VisualReIDGallery:
    """
    Stores appearance signatures (HSV color + brightness + aspect ratio) for seen
    objects so objects leaving and re-entering view are consistently recognized.
    """

    def __init__(self, max_entries: int = 48):
        self.max_entries = max_entries
        # key: track_id -> {label, sig, last_seen, active}
        self.prototypes: dict[int, dict] = {}
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
        self._orb = cv2.ORB_create(nfeatures=48, scaleFactor=1.2, nlevels=4, fastThreshold=12)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def extract_signature(self, bgr_frame: np.ndarray, box: list[int]) -> dict | None:
        h, w = bgr_frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 20:
            return None

        # Inner 70% core reduces background bleeding
        cx1 = int(np.clip(x1 + 0.15 * bw, 0, w - 1))
        cx2 = int(np.clip(x2 - 0.15 * bw, cx1 + 2, w))
        cy1 = int(np.clip(y1 + 0.15 * bh, 0, h - 1))
        cy2 = int(np.clip(y2 - 0.15 * bh, cy1 + 2, h))

        crop = bgr_frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hs_hist = cv2.calcHist([hsv], [0, 1], None, [16, 12], [0, 180, 0, 256])
        cv2.normalize(hs_hist, hs_hist, 0, 1, cv2.NORM_MINMAX)

        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256])
        cv2.normalize(v_hist, v_hist, 0, 1, cv2.NORM_MINMAX)

        # Structural ORB fingerprint (CLAHE normalized) — invariant to moderate color/exposure shift
        orb_des = None
        if crop.shape[0] >= 28 and crop.shape[1] >= 28:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            norm_g = self._clahe.apply(gray)
            _, orb_des = self._orb.detectAndCompute(norm_g, None)

        return {
            "hs_hist": hs_hist,
            "v_hist": v_hist,
            "orb_des": orb_des,
            "aspect": bw / float(max(1, bh)),
        }

    def _similarity(self, sig_a: dict, sig_b: dict) -> float:
        hs_corr = cv2.compareHist(sig_a["hs_hist"], sig_b["hs_hist"], cv2.HISTCMP_CORREL)
        v_corr = cv2.compareHist(sig_a["v_hist"], sig_b["v_hist"], cv2.HISTCMP_CORREL)
        hs_sim = max(0.0, float(hs_corr))
        v_sim = max(0.0, float(v_corr))
        aspect_ratio = min(sig_a["aspect"], sig_b["aspect"]) / max(sig_a["aspect"], sig_b["aspect"])

        da, db = sig_a.get("orb_des"), sig_b.get("orb_des")
        orb_sim = 0.0
        if da is not None and db is not None and len(da) >= 6 and len(db) >= 6:
            pairs = self._matcher.knnMatch(da, db, k=2)
            good = 0
            for pair in pairs:
                if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance:
                    good += 1
            orb_sim = min(1.0, good / float(max(6, min(len(da), len(db)) * 0.45)))
            return 0.50 * hs_sim + 0.18 * v_sim + 0.12 * aspect_ratio + 0.20 * orb_sim

        return 0.62 * hs_sim + 0.23 * v_sim + 0.15 * aspect_ratio

    def register(self, track_id: int, label: str, bgr_frame: np.ndarray, box: list[int], conf: float) -> None:
        """Save or refresh visual prototype when an object is confidently observed."""
        if conf < 0.35:
            return
        sig = self.extract_signature(bgr_frame, box)
        if sig is None:
            return

        now = time.time()
        existing = self.prototypes.get(track_id)
        if existing and existing["label"] == label.lower():
            # Smoothly adapt appearance across slight lighting/angle changes
            existing["sig"]["hs_hist"] = 0.75 * existing["sig"]["hs_hist"] + 0.25 * sig["hs_hist"]
            existing["sig"]["v_hist"] = 0.75 * existing["sig"]["v_hist"] + 0.25 * sig["v_hist"]
            existing["sig"]["aspect"] = 0.75 * existing["sig"]["aspect"] + 0.25 * sig["aspect"]
            existing["last_seen"] = now
            existing["active"] = True
        else:
            self.prototypes[track_id] = {
                "label": label.lower(),
                "sig": sig,
                "last_seen": now,
                "active": True,
            }

        if len(self.prototypes) > self.max_entries:
            oldest_id = min(self.prototypes, key=lambda tid: self.prototypes[tid]["last_seen"])
            del self.prototypes[oldest_id]

    def mark_departed(self, track_id: int) -> None:
        if track_id in self.prototypes:
            self.prototypes[track_id]["active"] = False
            self.prototypes[track_id]["last_seen"] = time.time()

    def recover_low_conf(
        self, bgr_frame: np.ndarray, box: list[int], label: str, conf: float, threshold: float
    ) -> tuple[bool, float, int | None]:
        """
        Check a borderline detection (below threshold) against remembered prototypes.
        Returns (accepted, boosted_conf, matched_old_track_id).
        """
        if conf >= threshold:
            return True, conf, None
        if conf < max(0.12, threshold - 0.16):
            return False, conf, None

        sig = self.extract_signature(bgr_frame, box)
        if sig is None:
            return False, conf, None

        lbl = label.lower()
        best_sim = 0.0
        best_tid = None
        for tid, proto in self.prototypes.items():
            if proto["label"] != lbl:
                continue
            sim = self._similarity(sig, proto["sig"])
            if sim > best_sim:
                best_sim = sim
                best_tid = tid

        if best_sim >= 0.72:
            boosted = min(0.82, max(threshold + 0.04, conf * 0.55 + best_sim * 0.42))
            return True, round(boosted, 3), best_tid
        return False, conf, None

    def match_returning_track(self, bgr_frame: np.ndarray, box: list[int], label: str) -> tuple[int | None, float]:
        """Find if a newly appeared object matches an inactive (departed) prototype of the same label."""
        sig = self.extract_signature(bgr_frame, box)
        if sig is None:
            return None, 0.0

        lbl = label.lower()
        best_sim = 0.0
        best_tid = None
        for tid, proto in self.prototypes.items():
            if proto["active"] or proto["label"] != lbl:
                continue
            sim = self._similarity(sig, proto["sig"])
            if sim > best_sim:
                best_sim = sim
                best_tid = tid

        if best_sim >= 0.76:
            return best_tid, round(best_sim, 2)
        return None, 0.0
