"""
Kalman Box Filter & Bayesian Log-Odds Belief Engine
==================================================
Provides zero-lag, jitter-free 30 FPS bounding-box tracking between async AI detections:
  1. 8-State Constant-Velocity Linear Kalman Filter:
       x = [cx, cy, w, h, vx, vy, vw, vh]^T
     Predicts box position smoothly at 30 FPS, fuses Lucas-Kanade optical flow
     displacements, and corrects only when a NEW AI generation arrives (with
     confidence-adaptive measurement covariance R).
  2. Bayesian Log-Odds Belief Filter:
       L_t = clip(L_{t-1} + alpha * logit(p_t) - decay, L_min, L_max)
       P_t = sigmoid(L_t)
     Suppresses 1-frame false-positive flicker while stabilizing real detections.
"""

import math
import numpy as np


def _sigmoid(x: float) -> float:
    x = max(-15.0, min(15.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(0.02, min(0.98, float(p)))
    return math.log(p / (1.0 - p))


class KalmanBoxFilter:
    """8-state constant-velocity Kalman filter for 2D bounding boxes [x1, y1, x2, y2]."""

    def __init__(self, initial_box: list[int], initial_conf: float = 0.6):
        cx, cy, w, h = self._xyxy_to_cwh(initial_box)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Initial covariance: moderate uncertainty in pos, wide prior in pixel/s velocity
        self.P = np.diag([36.0, 36.0, 49.0, 49.0, 90000.0, 90000.0, 12000.0, 12000.0])

        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)
        self.I8 = np.eye(8, dtype=np.float64)

        # Calibrated Bayesian prior: valid YOLO hits (>=0.22) start near neutral (~0.50)
        # and require either conf >= 0.36 or 2 hits to confirm (prevents 1-frame noise while
        # preserving real small/angled 0.25-0.45 objects).
        p_init = min(0.98, 0.44 + max(0.0, float(initial_conf) - 0.18) * 0.72)
        self.log_odds = max(-1.5, min(2.2, _logit(p_init)))
        self.hits = 1
        self.confirmed = initial_conf >= 0.36

    @staticmethod
    def _xyxy_to_cwh(box: list[int] | list[float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = box
        w = max(4.0, float(x2 - x1))
        h = max(4.0, float(y2 - y1))
        cx = float(x1) + 0.5 * w
        cy = float(y1) + 0.5 * h
        return cx, cy, w, h

    def get_box(self, frame_w: int = 1280, frame_h: int = 720) -> list[int]:
        cx, cy, w, h = self.x[:4]
        w = max(6.0, w)
        h = max(6.0, h)
        x1 = int(np.clip(round(cx - 0.5 * w), 0, max(1, frame_w - 2)))
        y1 = int(np.clip(round(cy - 0.5 * h), 0, max(1, frame_h - 2)))
        x2 = int(np.clip(round(cx + 0.5 * w), x1 + 2, frame_w))
        y2 = int(np.clip(round(cy + 0.5 * h), y1 + 2, frame_h))
        return [x1, y1, x2, y2]

    def get_velocity(self) -> tuple[float, float]:
        return float(self.x[4]), float(self.x[5])

    def get_belief_prob(self) -> float:
        return float(_sigmoid(self.log_odds))

    def predict(self, dt: float, flow_dx: float = 0.0, flow_dy: float = 0.0) -> None:
        """
        Advance Kalman state over dt seconds using constant-velocity kinematics
        plus optional Lucas-Kanade optical flow nudging.
        """
        dt = max(0.005, min(0.25, float(dt)))
        damp = 0.94  # Gentle velocity decay prevents runaway drift during brief occlusion

        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
            F[i + 4, i + 4] = damp

        # Process noise scales with dt (units: px and px/s)
        q_pos = (30.0 * dt) ** 2
        q_size = (20.0 * dt) ** 2
        q_vel = (480.0 * dt) ** 2
        q_vsize = (180.0 * dt) ** 2
        Q = np.diag([q_pos, q_pos, q_size, q_size, q_vel, q_vel, q_vsize, q_vsize])

        self.x = F @ self.x
        # Blend optical flow displacement softly into center & velocity if valid
        if abs(flow_dx) > 0.1 or abs(flow_dy) > 0.1:
            self.x[0] += flow_dx * 0.65
            self.x[1] += flow_dy * 0.65
            inst_vx = flow_dx / dt
            inst_vy = flow_dy / dt
            self.x[4] = 0.70 * self.x[4] + 0.30 * inst_vx
            self.x[5] = 0.70 * self.x[5] + 0.30 * inst_vy

        # Clamp box size positive
        self.x[2] = max(6.0, self.x[2])
        self.x[3] = max(6.0, self.x[3])

        self.P = F @ self.P @ F.T + Q

    def update(self, meas_box: list[int], raw_conf: float, is_miss: bool = False) -> float:
        """
        Perform Kalman measurement update when a new AI detection arrives,
        or decay Bayesian belief on an AI miss. Returns updated calibrated belief.
        """
        if is_miss:
            self.log_odds = max(-3.5, self.log_odds - 0.42)
            return self.get_belief_prob()

        z = np.array(self._xyxy_to_cwh(meas_box), dtype=np.float64)

        # Confidence-adaptive measurement noise: high confidence -> trust measurement tightly
        c_clamped = max(0.15, min(0.99, float(raw_conf)))
        noise_scale = (1.15 - c_clamped) * 3.0  # ~0.5 for 98%, ~2.5 for 30%
        r_pos = (7.0 * noise_scale) ** 2
        r_size = (11.0 * noise_scale) ** 2
        R = np.diag([r_pos, r_pos, r_size, r_size])

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        try:
            K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)

        self.x = self.x + K @ y
        self.x[2] = max(6.0, self.x[2])
        self.x[3] = max(6.0, self.x[3])

        I_KH = self.I8 - K @ self.H
        # Joseph stabilized covariance update
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        # Bayesian log-odds evidence accumulation: detections >=0.20 above detector floor add positive LLR
        p_obs = min(0.98, 0.54 + max(0.0, c_clamped - 0.18) * 0.65)
        llr = _logit(p_obs)
        self.log_odds = max(-3.5, min(4.2, self.log_odds * 0.82 + llr * 0.65))
        self.hits += 1
        if self.hits >= 2 or c_clamped >= 0.36:
            self.confirmed = True

        return self.get_belief_prob()

    def mahalanobis_distance(self, meas_box: list[int]) -> float:
        """Normalized statistical distance between predicted state and candidate box."""
        z = np.array(self._xyxy_to_cwh(meas_box), dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + np.diag([100.0, 100.0, 144.0, 144.0])
        try:
            d2 = float(y.T @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            d2 = float(np.sum((y / 30.0) ** 2))
        return math.sqrt(max(0.0, d2))
