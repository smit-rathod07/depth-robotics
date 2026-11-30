"""
Monocular Depth Estimation Module (Depth Anything V2 Small on Apple MPS)
========================================================================
Estimates per-pixel relative inverse depth in ~15ms on Apple Silicon MPS,
computes per-object closeness (0-100%) and proximity zones, and renders
colorized depth heatmaps for the robot vision console.
"""

import cv2
import numpy as np
import torch
from transformers import AutoModelForDepthEstimation


MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# Dimensions must be multiples of 14 (ViT patch size)
DEPTH_W = 252
DEPTH_H = 196


class DepthEstimator:
    """Fast FP16 Depth Anything V2 Small inference engine on MPS/CPU."""

    def __init__(self, device: str = "mps"):
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32

        print(f"[Depth] Loading {MODEL_ID} ({self.dtype} on {self.device})...")
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(MODEL_ID, dtype=self.dtype)
            .to(self.device)
            .eval()
        )

        # Pre-allocate ImageNet normalization tensors on target device
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

        # Warm up
        dummy = np.zeros((DEPTH_H, DEPTH_W, 3), dtype=np.uint8)
        self.estimate(dummy)
        print("[Depth] Warmed up and ready!")

    def estimate(self, bgr_frame: np.ndarray) -> np.ndarray:
        """
        Run monocular depth estimation on a BGR frame.

        Returns a float32 HxW inverse-depth array at DEPTH_H x DEPTH_W resolution
        where higher values represent closer surfaces.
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
        """
        Convert raw Depth-Anything-V2 inverse depth to a 0-100 closeness score.

        Empirically calibrated on indoor scenes where far walls ~0.5-1.2,
        mid objects ~1.8-3.2, and near objects <0.6m reach ~4.0-5.8+.
        """
        score = ((raw_val - 0.35) / 4.85) * 100.0
        return float(np.clip(score, 0.0, 100.0))

    @staticmethod
    def closeness_to_label(closeness: float) -> tuple[str, str]:
        """Return (zone_tag, estimated_distance_str) for a 0-100 closeness score."""
        # Approximate inverse mapping for quick robot & human intuition
        if closeness >= 80:
            return "VERY CLOSE", "~0.4m"
        if closeness >= 58:
            return "CLOSE", "~0.9m"
        if closeness >= 34:
            return "MID", "~1.8m"
        return "FAR", "~3.0m+"

    def sample_box_depth(self, depth_map: np.ndarray, box: list[int], frame_w: int, frame_h: int) -> dict:
        """
        Sample object closeness inside the inner 50% core of a bounding box
        to reject background pixels near box borders.
        """
        if depth_map is None or frame_w <= 0 or frame_h <= 0:
            return {"closeness": 0.0, "zone": "UNKNOWN", "est_dist": "?"}

        dh, dw = depth_map.shape[:2]
        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # Inner core (25% inset on each side)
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
            return {"closeness": 0.0, "zone": "UNKNOWN", "est_dist": "?"}

        raw_val = float(np.percentile(patch, 70))
        closeness = round(self.raw_to_closeness(raw_val), 1)
        zone, est_dist = self.closeness_to_label(closeness)
        return {
            "closeness": closeness,
            "zone": zone,
            "est_dist": est_dist,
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
