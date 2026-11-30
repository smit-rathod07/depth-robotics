"""
Monocular Depth Estimation & Metric Calibration Engine (Depth Anything V2)
==========================================================================
Combines Depth Anything V2 Small relative inverse depth with geometric pinhole
camera priors and object scale heuristics to produce continuous metric distance
estimates (in meters) with high statistical confidence for robot navigation.
"""

import math
import cv2
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# Dimensions must be multiples of 14 (ViT patch size)
DEPTH_W = 252
DEPTH_H = 196

# Real-world metric physical height/major axis priors (in meters)
CLASS_METRIC_SIZES = {
    "person": 1.70,
    "person_sitting": 1.25,
    "chair": 0.85,
    "desk": 0.75,
    "table": 0.75,
    "laptop": 0.24,
    "bottle": 0.25,
    "cup": 0.10,
    "cell phone": 0.15,
    "backpack": 0.45,
    "keyboard": 0.14,
    "mouse": 0.04,
    "wallet": 0.10,
    "book": 0.22,
    "spectacles": 0.045,
    "eyeglasses": 0.045,
    "sunglasses": 0.045,
    "cap": 0.14,
    "watch": 0.045,
    "pen": 0.14,
    "headphones": 0.18,
    "tv": 0.65,
    "monitor": 0.40,
    "door": 2.05,
}


class DepthEstimator:
    """Fast FP16 Depth Anything V2 Small inference + Calibrated Metric Fusion."""

    def __init__(self, device: str = "mps"):
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32

        print(f"[Depth] Loading {MODEL_ID} ({self.dtype} on {self.device})...")
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(MODEL_ID, dtype=self.dtype)
            .to(self.device)
            .eval()
        )

        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

        # Approximate focal length in pixels for 70° vertical FOV normalized to 720p
        self.focal_length_px = 720.0 / (2.0 * math.tan(math.radians(35.0)))  # ~1028 px

        # Warm up
        dummy = np.zeros((DEPTH_H, DEPTH_W, 3), dtype=np.uint8)
        self.estimate(dummy)
        print("[Depth] Calibrated metric estimator ready!")

    def estimate(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Run monocular depth estimation on a BGR frame.
        Returns float32 HxW inverse-depth array at DEPTH_H x DEPTH_W resolution.
        """
        small = cv2.resize(bgr_frame, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        tensor = (
            torch.from_numpy(rgb)
            .to(self.device, dtype=self.dtype)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        pixel_values = (tensor - self._mean) / self._std

        with torch.no_grad():
            pred = self.model(pixel_values=pixel_values).predicted_depth

        return pred[0].float().cpu().numpy()

    @staticmethod
    def raw_to_closeness(raw_val: float) -> float:
        """Convert raw Depth-Anything-V2 inverse depth to a 0-100 closeness score."""
        score = ((raw_val - 0.35) / 4.85) * 100.0
        return float(np.clip(score, 0.0, 100.0))

    @staticmethod
    def closeness_to_label(closeness: float) -> tuple[str, str]:
        """Return (zone_tag, estimated_distance_str) for a 0-100 closeness score."""
        if closeness >= 80:
            return "VERY CLOSE", "~0.4m"
        if closeness >= 58:
            return "CLOSE", "~0.9m"
        if closeness >= 34:
            return "MID", "~1.8m"
        return "FAR", "~3.0m+"

    def sample_box_depth(
        self,
        depth_map: np.ndarray | None,
        box: list[int],
        frame_w: int,
        frame_h: int,
        label: str = "",
        action_pose: str = "",
    ) -> dict:
        """
        Sample object depth and compute continuous calibrated metric distance.
        Fuses Depth Anything V2 monocular depth with pinhole geometric scale prior.
        """
        if depth_map is None or frame_w <= 0 or frame_h <= 0:
            return {
                "closeness": 0.0,
                "zone": "UNKNOWN",
                "est_dist": "?",
                "metric_dist_m": 2.5,
                "dist_confidence": 0.30,
                "dist_formatted": "unknown",
            }

        dh, dw = depth_map.shape[:2]
        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # Sample inner core (25% inset on all sides to reject background edges)
        cx1 = x1 + 0.25 * bw
        cx2 = x2 - 0.25 * bw
        cy1 = y1 + 0.25 * bh
        cy2 = y2 - 0.25 * bh

        dx1 = int(np.clip((cx1 / frame_w) * dw, 0, dw - 1))
        dx2 = int(np.clip((cx2 / frame_w) * dw, dx1 + 1, dw))
        dy1 = int(np.clip((cy1 / frame_h) * dh, 0, dh - 1))
        dy2 = int(np.clip((cy2 / frame_h) * dh, dy1 + 1, dh))

        patch = depth_map[dy1:dy2, dx1:dx2]
        if patch.size == 0:
            return {
                "closeness": 0.0,
                "zone": "UNKNOWN",
                "est_dist": "?",
                "metric_dist_m": 2.5,
                "dist_confidence": 0.30,
                "dist_formatted": "unknown",
            }

        raw_val = float(np.percentile(patch, 70))
        patch_std = float(np.std(patch))
        closeness = round(self.raw_to_closeness(raw_val), 1)
        zone, est_dist_bin = self.closeness_to_label(closeness)

        # ── 1. Monocular Inverse-Depth Metric Distance ───────────────────────
        # In indoor settings: Z_mono ≈ C / (raw_val + epsilon)
        # Calibrated: raw_val=5.0 -> ~0.45m; raw_val=2.5 -> ~0.95m; raw_val=1.2 -> ~1.85m; raw_val=0.6 -> ~3.2m
        epsilon = 0.15
        z_mono = float(np.clip(2.45 / (max(0.1, raw_val) + epsilon), 0.25, 6.0))

        # ── 2. Geometric Pinhole Distance Prior ──────────────────────────────
        lbl_clean = label.lower().strip()
        if "sit" in action_pose.lower() and lbl_clean == "person":
            real_size = CLASS_METRIC_SIZES["person_sitting"]
        else:
            real_size = CLASS_METRIC_SIZES.get(lbl_clean)

        z_geo = None
        if real_size is not None and bh >= 10:
            scale_f = (frame_h / 720.0) * self.focal_length_px
            z_geo = float(np.clip((scale_f * real_size) / bh, 0.25, 8.0))

        # ── 3. Bayesian Fusion of Monocular + Geometric ─────────────────────
        if z_geo is not None:
            # Weight depending on object size and depth patch consistency
            geo_weight = 0.55 if bh >= 60 else 0.35
            mono_weight = 1.0 - geo_weight
            metric_dist = round(mono_weight * z_mono + geo_weight * z_geo, 2)
            
            # Distance confidence: higher when geo and mono estimates agree closely
            discrepancy = abs(z_mono - z_geo) / max(0.5, (z_mono + z_geo) * 0.5)
            confidence = max(0.40, min(0.98, 0.95 - (discrepancy * 0.45) - (patch_std * 0.15)))
        else:
            metric_dist = round(z_mono, 2)
            confidence = max(0.35, min(0.85, 0.85 - (patch_std * 0.20)))

        # Format string
        if metric_dist < 0.60:
            formatted = f"{metric_dist:.2f}m [NEAR]"
        else:
            formatted = f"{metric_dist:.2f}m"

        return {
            "closeness": closeness,
            "zone": zone,
            "est_dist": formatted,
            "metric_dist_m": metric_dist,
            "dist_confidence": round(confidence, 2),
            "dist_formatted": formatted,
            "raw_depth": round(raw_val, 3),
        }

    @staticmethod
    def colorize(depth_map: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Render a clean Inferno heatmap (bright yellow/orange = close, purple/black = far)."""
        if depth_map is None:
            return np.zeros((target_h, target_w, 3), dtype=np.uint8)

        d_min = float(depth_map.min())
        d_max = max(float(depth_map.max()), d_min + 1.5)
        norm = np.clip((depth_map - d_min) / (d_max - d_min), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        return cv2.resize(colored, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
