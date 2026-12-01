"""
Robot Vision & Autonomous Learning Console — 30+ FPS Multi-Threaded Engine
==========================================================================
http://localhost:5050

Integrates:
  1. Triple-Detector Fusion (YOLO11m + YOLOv8l-Worldv2 + Custom YOLO on Apple MPS)
  2. Depth Anything V2 with Calibrated Metric Distance & Continuous Confidence
  3. 3D Liveness & Anti-False-Positive Filter (Rejects hung clothes, reflections, photos)
  4. 2D Metric SLAM Occupancy Grid & A* Autonomous Path Planning (Go to target & Return Home)
  5. Self-Learning Reinforcement Learning Robot (Learns via trial-and-error & failure iteration)
  6. Real-World Hardware Bridge (Serial / WiFi differential PWM motor controller)
  7. High-FPS Asynchronous Pipeline: Decoupled camera capture & optical flow streaming
"""

from collections import deque
import json
import math
import os
import sys
import threading
import time
import cv2
from flask import Flask, Response, jsonify, render_template_string, request as flask_request
import numpy as np

from custom_trainer import CustomFineTuner
from detector_fusion import FusionDetector
from flow_reid import OpticalFlowTracker, VisualReIDGallery
from google_lens_engine import GoogleLensEngine
from liveness_filter import LivenessVerifier
from memory_brain import OllamaBrain, SpatialMemory
from pose_expressions import HumanPoseAndExpressions, draw_pose_and_face_overlay
from robot_brain_rl import SelfLearningRobotManager, RobotHardwareBridge
from spatial_slam_map import SpatialSLAMMap
from tracker_danger import ObjectTracker, draw_tracked_overlay
from vision_depth import DepthEstimator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_env() -> None:
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip()


load_env()
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
MEMORY_FILE = os.path.join(BASE_DIR, "detection_memory.json")

INPUT_SIZE = 384
CAMERA_INDEX = 0
SERVER_BOOT_ID = str(int(time.time()))


# ─── Shared Runtime State & Engines ──────────────────────────────────────────
memory = SpatialMemory(MEMORY_FILE)
lens_engine: GoogleLensEngine | None = None
fusion_detector: FusionDetector | None = None
fine_tuner: CustomFineTuner | None = None
depth_est: DepthEstimator | None = None
pose_expr: HumanPoseAndExpressions | None = None
flow_tracker: OpticalFlowTracker | None = None
reid_gallery: VisualReIDGallery | None = None
tracker: ObjectTracker | None = None
liveness_verifier = LivenessVerifier()
slam_map = SpatialSLAMMap(map_size_m=12.0, resolution_m=0.06)
rl_manager = SelfLearningRobotManager()
hardware_bridge = RobotHardwareBridge()

state_lock = threading.Lock()
latest_raw_frame: np.ndarray | None = None
latest_rgb_frame: np.ndarray | None = None
latest_depth_vis: np.ndarray | None = None
latest_depth_map: np.ndarray | None = None
latest_jpeg_bytes: bytes | None = None
latest_tracked: list[dict] = []
latest_math_logs: deque = deque(maxlen=25)
latest_safety: dict = {
    "level": "SAFE",
    "headline": "Vision System Initializing…",
    "steering": "FORWARD OK",
    "closest_dist": None,
    "danger_count": 0,
    "caution_count": 0,
}

active_ui_tab = "vision"  # "vision" | "math" | "slam" | "rl" | "hardware"
view_mode = "rgb"         # "rgb" | "depth" | "split"
speed_mode = "fluent"     # "fluent" | "precision"
show_skeleton = True
show_flow = True
conf_threshold = 0.25
fps_value = 0.0
ai_hz_val = 0.0
yolo_ms_val = 0.0
depth_ms_val = 0.0
pose_ms_val = 0.0
flow_ms_val = 0.0
latest_flow_info: dict = {"points": 0, "camera_moving": False}
running = True


def queue_classes_update(new_classes: list[str]) -> None:
    if fusion_detector is not None:
        fusion_detector.queue_class_update(new_classes)


def on_custom_model_trained(weights_path: str) -> None:
    if fusion_detector is not None:
        fusion_detector.load_custom_model(weights_path)


def provide_brain_inputs():
    with state_lock:
        frame = latest_raw_frame.copy() if latest_raw_frame is not None else None
        dets = list(latest_tracked)
        safety = dict(latest_safety)
    return frame, dets, safety


brain = OllamaBrain(memory=memory, ollama_api_key=OLLAMA_API_KEY, on_classes_updated=queue_classes_update)


# ─── Flask Web Application ───────────────────────────────────────────────────
app = Flask(__name__)

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robot Vision & Autonomous Learning Console</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, sans-serif;
            background: #090a12; color: #e2e8f0; min-height: 100vh; overflow-x: hidden;
        }
        .header {
            background: linear-gradient(135deg, #0e1222, #161e38);
            padding: 10px 18px;
            display: flex; align-items: center; justify-content: space-between;
            border-bottom: 1px solid #232845; gap: 12px; flex-wrap: wrap;
        }
        .title-wrap { display:flex; align-items:center; gap:10px; }
        .header h1 {
            font-size: 16px; font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .main-tabs { display:flex; gap:6px; background:#0b0e1b; padding:4px; border-radius:8px; border:1px solid #252b4d; }
        .mtab-btn {
            background: transparent; color: #94a3b8; border:none; border-radius:6px;
            padding: 6px 14px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.2s;
        }
        .mtab-btn.active { background: #2563eb; color: #fff; box-shadow: 0 2px 8px rgba(37,99,235,0.4); }

        .view-tabs { display:flex; gap:4px; background:#0d0f1d; padding:3px; border-radius:8px; border:1px solid #262b4d; }
        .tab-btn {
            background: transparent; color: #94a3b8; border:none; border-radius:6px;
            padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
        }
        .tab-btn.active { background: #3b82f6; color: #fff; }

        .stats { display:flex; gap:12px; font-size:12px; align-items:center; }
        .stat { display:flex; align-items:center; gap:5px; }
        .dot { width:8px; height:8px; border-radius:50%; background:#22c55e; animation:pulse 2s infinite; }
        .dot.analyzing { background:#f59e0b; }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.35} }

        .safety-bar {
            padding: 8px 18px; display: flex; align-items: center; justify-content: space-between;
            font-size: 12px; font-weight: 700; letter-spacing: 0.5px;
            border-bottom: 1px solid #232845; transition: background 0.25s;
        }
        .safety-SAFE    { background: linear-gradient(90deg, #052e16, #064e3b); color: #86efac; }
        .safety-CAUTION { background: linear-gradient(90deg, #451a03, #78350f); color: #fde047; }
        .safety-DANGER  { background: linear-gradient(90deg, #450a0a, #7f1d1d); color: #fca5a5; animation: warnPulse 1s infinite; }
        @keyframes warnPulse { 0%,100%{opacity:1} 50%{opacity:0.85} }

        .steer-pill {
            padding: 3px 10px; border-radius: 999px; font-size: 11px;
            background: rgba(0,0,0,0.35); border: 1px solid currentColor;
        }

        .main-container { display:grid; grid-template-columns:1fr 430px; height:calc(100vh - 90px); }
        .display-panel {
            background:#070913; padding:12px; display:flex; align-items:center;
            justify-content:center; overflow:hidden; position:relative;
        }
        #vcanvas, #mapcanvas, #rlcanvas {
            max-width:100%; max-height:100%; width:auto; height:auto;
            display:block; border-radius:10px;
            border:1px solid #232b42; box-shadow:0 12px 36px rgba(0,0,0,0.7);
        }

        .sidebar {
            background:#0d0f1b; border-left:1px solid #212640;
            overflow-y:auto; display:flex; flex-direction:column;
        }
        .section { padding:12px 14px; border-bottom:1px solid #1a1e33; }
        .section h2 {
            font-size:11px; font-weight:700; text-transform:uppercase;
            letter-spacing:0.8px; color:#94a3b8; margin-bottom:8px;
            display:flex; align-items:center; gap:6px;
        }
        .badge { font-size:9px; padding:2px 6px; border-radius:8px; font-weight:700; }
        .b-green  { background:rgba(34,197,94,0.18); color:#4ade80; border:1px solid rgba(34,197,94,0.35); }
        .b-purple { background:linear-gradient(90deg,#7c3aed,#db2777); color:#fff; }
        .b-blue   { background:linear-gradient(90deg,#0284c7,#2563eb); color:#fff; }
        .b-amber  { background:rgba(245,158,11,0.22); color:#fde047; border:1px solid rgba(245,158,11,0.45); }
        .b-red    { background:rgba(239,68,68,0.22); color:#fca5a5; border:1px solid rgba(239,68,68,0.45); }

        .row { display:flex; gap:8px; align-items:center; }
        input[type=range] { flex:1; accent-color:#38bdf8; }
        .conf-val { font-size:12px; font-weight:700; color:#38bdf8; min-width:32px; }

        .input-row { display:flex; gap:6px; margin-top:7px; }
        .input-row input {
            flex:1; background:#16192c; border:1px solid #292e50; color:#fff;
            padding:6px 9px; border-radius:6px; font-size:12px; outline:none;
        }
        .input-row input:focus { border-color:#38bdf8; }
        button {
            background:#2563eb; color:#fff; border:none; padding:6px 12px;
            border-radius:6px; font-size:12px; font-weight:600; cursor:pointer;
            display:flex; align-items:center; gap:4px;
        }
        button:hover { background:#1d4ed8; }
        button.sec {
            background:#1e243d; color:#94a3b8; border:1px solid #30375a;
        }
        button.sec:hover { background:#283152; color:#fff; }
        button.danger { background:#dc2626; color:#fff; }
        button.danger:hover { background:#b91c1c; }

        .det-list { list-style:none; display:flex; flex-direction:column; gap:6px; max-height:220px; overflow-y:auto; }
        .det-card {
            background:#14172a; border:1px solid #222845; border-radius:8px;
            padding:7px 10px; font-size:11px; display:flex; flex-direction:column; gap:3px;
        }
        .det-top { display:flex; align-items:center; gap:6px; }
        .det-label { font-weight:700; color:#f1f5f9; font-size:12px; }
        .det-meta { display:flex; gap:8px; color:#94a3b8; font-size:10px; flex-wrap:wrap; }

        .slam-panel, .rl-panel { display:none; flex-direction:column; gap:10px; width:100%; height:100%; }
        .slam-panel.active, .rl-panel.active { display:flex; }
        .nav-card {
            background:#141829; border:1px solid #222b46; border-radius:8px; padding:9px 12px;
            display:flex; flex-direction:column; gap:6px;
        }
        .nav-actions { display:flex; gap:8px; flex-wrap:wrap; }

        .metric-pill {
            background:rgba(56,189,248,0.12); color:#38bdf8; border:1px solid rgba(56,189,248,0.3);
            padding:2px 7px; border-radius:6px; font-size:10px; font-weight:600;
        }
        .liveness-live {
            background:rgba(34,197,94,0.15); color:#4ade80; border:1px solid rgba(34,197,94,0.35);
            padding:2px 6px; border-radius:6px; font-size:10px; font-weight:700;
        }
        .liveness-filter {
            background:rgba(245,158,11,0.15); color:#fbbf24; border:1px solid rgba(245,158,11,0.35);
            padding:2px 6px; border-radius:6px; font-size:10px; font-weight:700;
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="title-wrap">
            <span style="font-size:18px;">🤖</span>
            <h1>ROBOT VISION & AUTONOMOUS AGENT</h1>
            <div class="main-tabs">
                <button class="mtab-btn active" id="tab-v" onclick="switchMainTab('vision')">👁️ Vision Pro</button>
                <button class="mtab-btn" id="tab-l" onclick="switchMainTab('lens')">🔍 Google Lens</button>
                <button class="mtab-btn" id="tab-t" onclick="switchMainTab('train')">🎓 Train & Correct</button>
                <button class="mtab-btn" id="tab-m" onclick="switchMainTab('math')">🧮 CV Math</button>
                <button class="mtab-btn" id="tab-s" onclick="switchMainTab('slam')">🗺️ 2D SLAM & Map</button>
                <button class="mtab-btn" id="tab-r" onclick="switchMainTab('rl')">🧠 RL Learning</button>
                <button class="mtab-btn" id="tab-h" onclick="switchMainTab('hardware')">🔌 Hardware</button>
            </div>
        </div>

        <div class="view-tabs" id="view-mode-tabs">
            <button class="tab-btn active" id="tab-rgb" onclick="setViewMode('rgb')">RGB</button>
            <button class="tab-btn" id="tab-depth" onclick="setViewMode('depth')">Depth 3D</button>
            <button class="tab-btn" id="tab-split" onclick="setViewMode('split')">Split</button>
            <button class="tab-btn" id="tab-skel" onclick="toggleOpt('skeleton')">🦴 Skeleton</button>
            <button class="tab-btn" id="tab-flow" onclick="toggleOpt('flow')">🌊 Flow</button>
            <button class="tab-btn active" id="tab-speed" onclick="toggleSpeedMode()" title="Switch between 30Hz Fluent (FP16 + staggered World/Depth) and Precision (full every tick)">⚡ Fluent 30Hz</button>
            <button class="tab-btn active" id="tab-profile" onclick="cycleProfile()" title="Cycle Detector: Universal (4585+80+Custom) vs General Pretrained vs Fine-Tuned Everyday">🧠 Universal 4585</button>
        </div>

        <div class="stats">
            <div class="stat"><span class="dot" id="live-dot"></span> <span id="fps-d">30.0 FPS</span></div>
            <div class="stat"><span id="ms-d">YOLO --ms | Depth --ms</span></div>
            <div class="stat"><span class="badge b-blue" id="cam-badge">CAM STEADY</span></div>
        </div>
    </div>

    <div class="safety-bar safety-SAFE" id="safety-bar">
        <span id="safety-text">PATH CLEAR — Real-Time Spatial Awareness Active</span>
        <span class="steer-pill" id="steer-pill">FORWARD OK</span>
    </div>

    <div class="main-container">
        <!-- Main Display View Area -->
        <div class="display-panel">
            <!-- 1. Live Vision Canvas -->
            <div id="vision-container" style="display:flex;align-items:center;justify-content:center;width:100%;height:100%;position:relative;">
                <canvas id="vcanvas" title="Click any object box to inspect with Google Lens"></canvas>
                <button onclick="runLensScan(null)" style="position:absolute;top:14px;right:18px;background:rgba(14,165,233,0.9);border:1px solid #38bdf8;font-size:11px;padding:5px 10px;">🔍 Lens Scan Scene</button>
                <div id="stream-status" style="position:absolute;bottom:20px;right:22px;background:rgba(15,23,42,0.9);color:#94a3b8;padding:6px 14px;border-radius:999px;font-size:11px;border:1px solid #334155;">Connecting camera…</div>
            </div>

            <!-- 1b. Google Lens Universal Visual & Web Intelligence Panel -->
            <div id="lens-container" style="display:none;width:100%;height:100%;flex-direction:column;gap:12px;padding:16px;overflow-y:auto;background:#0a0d18;">
                <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px 16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <div>
                        <h3 style="font-size:14px;color:#38bdf8;">🔍 Google Lens Engine (CLIP 512D + Qwen3-VL OCR + Live Internet)</h3>
                        <div style="font-size:10px;color:#94a3b8;">Identifies any living or non-living object, reads text/brands, and learns new concepts directly from Wikipedia & Wikimedia</div>
                    </div>
                    <div style="display:flex;gap:8px;">
                        <button onclick="runLensScan(null)">🔍 Scan Full Scene</button>
                        <button class="sec" onclick="runLensScan('center')">🎯 Scan Center</button>
                    </div>
                </div>

                <div style="display:flex;gap:12px;flex-wrap:wrap;">
                    <div style="flex:1;min-width:260px;background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">🤖 Multimodal Recognition & OCR</h4>
                        <div id="lens-vlm-box" style="font-size:11px;color:#94a3b8;line-height:1.5;">Click "Scan Full Scene" or click any object in Vision Pro.</div>
                    </div>
                    <div style="flex:1;min-width:260px;background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">🌐 Wikipedia & Web Knowledge Card</h4>
                        <div id="lens-wiki-box" style="font-size:11px;color:#94a3b8;line-height:1.5;">No encyclopedia lookup yet.</div>
                    </div>
                </div>

                <div style="display:flex;gap:12px;flex-wrap:wrap;">
                    <div style="flex:1;min-width:260px;background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">🧬 CLIP Visual Memory & Living/Non-Living Scores</h4>
                        <div id="lens-clip-box" style="font-size:11px;color:#94a3b8;">Ready.</div>
                    </div>
                    <div style="flex:1;min-width:260px;background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">🌍 Auto-Learn Any Concept from the Internet</h4>
                        <div style="display:flex;gap:6px;margin-bottom:6px;">
                            <input type="text" id="lens-web-topic" placeholder="Type anything: arduino, golden retriever, mango, chair…" style="flex:1;font-size:11px;">
                            <button onclick="learnFromWeb()" id="lens-web-btn" style="background:#16a34a;">🌐 Learn from Web</button>
                        </div>
                        <div id="lens-web-status" style="font-size:10px;color:#94a3b8;">Downloads real Wikimedia photos, filters with CLIP, embeds vectors, and expands YOLO classes!</div>
                    </div>
                </div>
            </div>

            <!-- 2. SLAM Metric Occupancy Grid Map Canvas -->
            <div id="slam-container" class="slam-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;padding:0 8px;">
                    <span style="font-size:13px;font-weight:700;color:#38bdf8;">🗺️ 2D Metric SLAM Map (12m x 12m)</span>
                    <span id="slam-pose-hud" style="font-size:11px;color:#94a3b8;">Pose: (0.00m, 0.00m, 0°)</span>
                </div>
                <div style="display:flex;align-items:center;justify-content:center;flex:1;">
                    <canvas id="mapcanvas" width="320" height="320"></canvas>
                </div>
            </div>

            <!-- 3. RL Self-Learning Robot Simulation Canvas -->
            <div id="rl-container" class="rl-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;padding:0 8px;">
                    <span style="font-size:13px;font-weight:700;color:#4ade80;">🧠 Continuous Trial-and-Error Learning Simulation</span>
                    <button class="sec" id="rl-toggle-btn" onclick="toggleRLTraining()">▶ Start RL Training</button>
                </div>
                <div style="display:flex;align-items:center;justify-content:center;flex:1;">
                    <canvas id="rlcanvas" width="320" height="320"></canvas>
                </div>
            </div>

            <!-- 4. Hardware Bridge Panel -->
            <div id="hw-container" style="display:none;width:100%;height:100%;flex-direction:column;justify-content:center;align-items:center;gap:16px;padding:30px;">
                <div style="background:#13172c;border:1px solid #283156;border-radius:12px;padding:24px;max-width:540px;width:100%;">
                    <h3 style="font-size:15px;color:#38bdf8;margin-bottom:12px;">🔌 Physical Robot Hardware Bridge</h3>
                    <p style="font-size:12px;color:#94a3b8;line-height:1.6;margin-bottom:14px;">
                        Connect an ESP32 or Raspberry Pi running <code>esp32_robot_firmware.ino</code>.
                        Differential drive steering signals are broadcast live over USB Serial / WiFi.
                    </p>
                    <div style="display:flex;justify-content:space-between;margin-bottom:12px;font-size:12px;">
                        <span>Serial Port: <code style="color:#4ade80;">/dev/tty.usbserial*</code></span>
                        <span class="badge b-amber" id="hw-status-badge">STANDBY</span>
                    </div>
                    <div style="display:flex;gap:10px;">
                        <button onclick="sendManualMotor('FORWARD')">⬆ Forward</button>
                        <button onclick="sendManualMotor('TURN_LEFT')">⬅ Left</button>
                        <button onclick="sendManualMotor('TURN_RIGHT')">➡ Right</button>
                        <button class="danger" onclick="sendManualMotor('STOP')">⏹ Stop</button>
                    </div>
                </div>
            </div>

            <!-- 5. CV Math & Failure Analyzer Panel -->
            <div id="math-container" style="display:none;width:100%;height:100%;flex-direction:column;gap:12px;padding:18px;overflow-y:auto;background:#0a0d18;">
                <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px 16px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                        <h3 style="font-size:14px;color:#38bdf8;">🧮 Real-Time Detection Math & Failure Analyzer</h3>
                        <span class="badge b-blue" id="math-mode-badge">FLUENT 30Hz (FP16 + STAGGERED)</span>
                    </div>
                    <div style="font-size:11px;color:#94a3b8;line-height:1.5;">
                        Pipeline: <b>Capture (30 FPS)</b> → <b>LK Optical Flow Warp</b> (lag comp) →
                        <b>8D Kalman Filter</b> <code>[cx, cy, w, h, vx, vy, vw, vh]</code> →
                        <b>Bayesian Log-Odds Belief</b> <code>L_t = L_{t-1} + log(P/(1-P))</code> →
                        <b>Least-Squares Plane R² + Relief σZ + FG-BG ΔZ Liveness</b>
                    </div>
                </div>

                <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px 16px;">
                    <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">Active Track State Vectors (Live Kinematics & 3D Spoof Telemetry)</h4>
                    <div style="overflow-x:auto;">
                        <table style="width:100%;border-collapse:collapse;font-size:11px;text-align:left;">
                            <thead>
                                <tr style="color:#64748b;border-bottom:1px solid #222b46;">
                                    <th style="padding:5px;">Track</th>
                                    <th style="padding:5px;">Raw → Belief</th>
                                    <th style="padding:5px;">Kalman Velocity</th>
                                    <th style="padding:5px;">Relief σZ</th>
                                    <th style="padding:5px;">Plane R²</th>
                                    <th style="padding:5px;">FG-BG ΔZ</th>
                                    <th style="padding:5px;">Liveness / Status</th>
                                </tr>
                            </thead>
                            <tbody id="math-tracks-body">
                                <tr><td colspan="7" style="color:#64748b;padding:8px;">Waiting for tracked objects…</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px 16px;flex:1;min-height:160px;overflow-y:auto;">
                    <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:8px;">Spoof Rejection & 3D Liveness Audit Log</h4>
                    <div id="math-audit-log" style="display:flex;flex-direction:column;gap:5px;font-size:11px;font-family:ui-monospace,monospace;">
                        <div style="color:#64748b;">No liveness events recorded yet…</div>
                    </div>
                </div>
            </div>

            <!-- 6. Active Correction Loop & Training Workbench -->
            <div id="train-container" style="display:none;width:100%;height:100%;gap:12px;padding:14px;overflow-y:auto;background:#0a0d18;">
                <div style="flex:1.25;display:flex;flex-direction:column;gap:10px;min-width:0;">
                    <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:10px 14px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <div>
                            <h3 style="font-size:13px;color:#38bdf8;">🎓 Human-in-the-Loop Correction Studio (Never Train on Raw Errors)</h3>
                            <div style="font-size:10px;color:#94a3b8;">Grab live frame → Drag boxes manually or relabel mistakes → Verify & save to 70/20/10 split</div>
                        </div>
                        <button onclick="stageLiveFrame()">📸 Grab Live Frame</button>
                    </div>

                    <div style="background:#000;border:1px solid #283156;border-radius:10px;overflow:hidden;position:relative;display:flex;justify-content:center;align-items:center;">
                        <canvas id="train-canvas" width="640" height="360" style="width:100%;max-height:340px;object-fit:contain;cursor:crosshair;"></canvas>
                        <div id="train-canvas-hint" style="position:absolute;color:#64748b;font-size:12px;pointer-events:none;">Click "📸 Grab Live Frame" to inspect & correct YOLO detections</div>
                    </div>

                    <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:10px 12px;display:flex;flex-direction:column;gap:8px;">
                        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                            <span style="font-size:11px;color:#94a3b8;">Draw Class:</span>
                            <select id="tc-class" style="background:#0d101d;color:#e2e8f0;border:1px solid #2d3861;border-radius:6px;padding:4px 8px;font-size:11px;">
                                <option value="0">0: keyboard</option>
                            </select>
                            <input type="text" id="tc-new-cls" placeholder="+ Any new class (unlimited)…" style="width:155px;font-size:11px;">
                            <button onclick="addUnlimitedClass()" class="sec">+ Class</button>
                            <span style="font-size:11px;color:#94a3b8;">Condition:</span>
                            <select id="tc-cond" style="background:#0d101d;color:#e2e8f0;border:1px solid #2d3861;border-radius:6px;padding:4px 8px;font-size:11px;">
                                <option value="angle">Different Angle</option>
                                <option value="low_light">Low Light / Glare</option>
                                <option value="occluded">Partial Occlusion</option>
                                <option value="far_distance">Far / Close Distance</option>
                                <option value="motion_blur">Motion Blur</option>
                                <option value="cluttered">Cluttered Background</option>
                                <option value="negative">No Target Object (Negative)</option>
                            </select>
                            <span style="font-size:11px;color:#94a3b8;">Split:</span>
                            <select id="tc-split" style="background:#0d101d;color:#e2e8f0;border:1px solid #2d3861;border-radius:6px;padding:4px 8px;font-size:11px;">
                                <option value="auto">Auto 70/20/10</option>
                                <option value="train">train/</option>
                                <option value="val">val/</option>
                                <option value="test">test/</option>
                            </select>
                        </div>

                        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                            <select id="tc-mistake" style="background:#0d101d;color:#e2e8f0;border:1px solid #2d3861;border-radius:6px;padding:4px 8px;font-size:11px;">
                                <option value="missed_object">Mistake: Missed Object</option>
                                <option value="wrong_class">Mistake: Wrong Class</option>
                                <option value="false_positive">Mistake: False Positive</option>
                                <option value="partial_box">Mistake: Bad Box / Partial</option>
                                <option value="hard_negative">Mistake: Hard Negative</option>
                                <option value="verified_true">Verified Correct</option>
                            </select>
                            <input type="text" id="tc-note" placeholder="Correction note (e.g. Mouse confused as keyboard)" style="flex:1;min-width:140px;font-size:11px;">
                            <button onclick="saveVerifiedSample(false)" style="background:#16a34a;">✅ Verify & Save</button>
                            <button onclick="saveVerifiedSample(true)" class="sec" title="Save empty label to reduce false positives">🚫 Save Negative</button>
                        </div>

                        <div id="tc-boxes-list" style="display:flex;gap:6px;flex-wrap:wrap;font-size:10px;color:#94a3b8;">
                            <span>Boxes on frame: none staged</span>
                        </div>
                    </div>
                </div>

                <div style="flex:0.95;display:flex;flex-direction:column;gap:10px;min-width:260px;">
                    <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                            <h4 style="font-size:12px;color:#cbd5e1;">📦 `everyday_objects/` Dataset & Splits</h4>
                            <span class="badge b-blue" id="tc-total-badge">0 imgs</span>
                        </div>
                        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;font-size:11px;text-align:center;margin-bottom:8px;">
                            <div style="background:#0d101d;padding:6px;border-radius:6px;"><div style="color:#64748b;font-size:9px;">TRAIN</div><b id="tc-n-train" style="color:#4ade80;">0</b></div>
                            <div style="background:#0d101d;padding:6px;border-radius:6px;"><div style="color:#64748b;font-size:9px;">VAL</div><b id="tc-n-val" style="color:#38bdf8;">0</b></div>
                            <div style="background:#0d101d;padding:6px;border-radius:6px;"><div style="color:#64748b;font-size:9px;">TEST</div><b id="tc-n-test" style="color:#c084fc;">0</b></div>
                            <div style="background:#0d101d;padding:6px;border-radius:6px;"><div style="color:#64748b;font-size:9px;">NEGATIVES</div><b id="tc-n-neg" style="color:#fbbf24;">0</b></div>
                        </div>
                        <div id="tc-class-bars" style="font-size:10px;color:#94a3b8;display:flex;flex-direction:column;gap:3px;"></div>
                    </div>

                    <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                            <h4 style="font-size:12px;color:#cbd5e1;">🔥 Fine-Tune & Unseen Test Benchmark</h4>
                            <button onclick="startFineTune()" id="tc-train-btn" style="background:#8b5cf6;">▶ Fine-Tune (25 ep)</button>
                        </div>
                        <div id="tc-train-status" style="font-size:11px;color:#94a3b8;margin-bottom:8px;">Ready.</div>
                        <div id="tc-bench-box" style="background:#0d101d;border:1px solid #222b46;border-radius:6px;padding:8px;font-size:10px;color:#cbd5e1;">
                            No unseen test benchmark recorded yet.
                        </div>
                    </div>

                    <div style="background:#13172c;border:1px solid #283156;border-radius:10px;padding:12px;flex:1;min-height:120px;overflow-y:auto;">
                        <h4 style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">📝 Correction Log (Image | Mistake | Correction)</h4>
                        <div id="tc-log-list" style="display:flex;flex-direction:column;gap:4px;font-size:10px;">
                            <div style="color:#64748b;">Waiting for corrections…</div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Sidebar Controls & Telemetry -->
        <div class="sidebar">
            <!-- Detection & 3D Liveness Section -->
            <div class="section">
                <h2>
                    ⚙️ Detection & 3D Liveness
                    <span class="badge b-green" style="margin-left:auto;">ANTI-FALSE+ ON</span>
                </h2>
                <div class="row">
                    <span style="font-size:11px;color:#94a3b8;">Confidence:</span>
                    <input type="range" id="cslider" min="10" max="90" value="25" step="5">
                    <span class="conf-val" id="cval">25%</span>
                    <button class="sec" onclick="saveSnap()">📸 Snap</button>
                </div>
                <div class="input-row">
                    <input type="text" id="new-class" placeholder="Add custom object (e.g. wallet, keys, wrench)…">
                    <button onclick="addClass()">+ Tune</button>
                </div>
            </div>

            <!-- Autonomous Navigation & SLAM Section -->
            <div class="section">
                <h2>🧭 Autonomous Navigation & Memory</h2>
                <div class="nav-card">
                    <div style="display:flex;justify-content:space-between;font-size:11px;">
                        <span style="color:#94a3b8;">Nav Status:</span>
                        <span id="nav-status-lbl" style="color:#4ade80;font-weight:700;">IDLE</span>
                    </div>
                    <div class="nav-actions">
                        <button onclick="returnHome()">🏠 Return Home (0, 0)</button>
                        <button class="sec" onclick="openNavTarget()">🎯 Go to Object…</button>
                    </div>
                </div>
            </div>

            <!-- Live Tracked Objects with 3D Liveness & Metric Distance -->
            <div class="section">
                <h2>
                    🎯 Live Detections & Liveness
                    <span class="badge b-blue" id="obj-count" style="margin-left:auto;">0 live</span>
                </h2>
                <ul class="det-list" id="det-list">
                    <li style="color:#64748b;font-size:11px;padding:8px;">Scanning visual scene…</li>
                </ul>
            </div>

            <!-- RL Training Telemetry Section -->
            <div class="section">
                <h2>
                    🧠 Self-Learning Progress
                    <span class="badge b-purple" id="rl-ep-badge" style="margin-left:auto;">EP 0</span>
                </h2>
                <div style="font-size:11px;display:flex;flex-direction:column;gap:5px;">
                    <div style="display:flex;justify-content:space-between;">
                        <span style="color:#94a3b8;">Success Rate:</span>
                        <span id="rl-succ-rate" style="color:#4ade80;font-weight:700;">0.0%</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;">
                        <span style="color:#94a3b8;">Exploration Epsilon:</span>
                        <span id="rl-epsilon" style="color:#38bdf8;">0.85</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;">
                        <span style="color:#94a3b8;">Learned State-Actions:</span>
                        <span id="rl-states" style="color:#c084fc;">0 rules</span>
                    </div>
                </div>
            </div>

            <!-- Spatial Memory Section -->
            <div class="section">
                <h2>
                    🧠 Spatial Memory
                    <span class="badge b-purple" id="mem-count" style="margin-left:auto;">0 known</span>
                </h2>
                <div id="mem-list" style="display:flex;flex-direction:column;gap:5px;max-height:140px;overflow-y:auto;font-size:11px;">
                    <div style="color:#64748b;">Building spatial memory…</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let currentMainTab = 'vision';
        let seenServerId = null;

        function switchMainTab(tab) {
            currentMainTab = tab;
            ['v', 'l', 't', 'm', 's', 'r', 'h'].forEach(k => {
                const b = document.getElementById('tab-' + k);
                if (b) b.className = 'mtab-btn' + ((tab[0] === k) ? ' active' : '');
            });

            document.getElementById('vision-container').style.display = (tab === 'vision') ? 'flex' : 'none';
            document.getElementById('lens-container').style.display = (tab === 'lens') ? 'flex' : 'none';
            document.getElementById('train-container').style.display = (tab === 'train') ? 'flex' : 'none';
            document.getElementById('math-container').style.display = (tab === 'math') ? 'flex' : 'none';
            document.getElementById('slam-container').style.display = (tab === 'slam') ? 'flex' : 'none';
            document.getElementById('rl-container').style.display = (tab === 'rl') ? 'flex' : 'none';
            document.getElementById('hw-container').style.display = (tab === 'hardware') ? 'flex' : 'none';
            document.getElementById('view-mode-tabs').style.display = (tab === 'vision') ? 'flex' : 'none';
            if (tab === 'train') refreshTrainTab();
        }

        async function cycleProfile() {
            const r = await fetch('/api/profile/cycle', {method:'POST'});
            const res = await r.json();
            syncProfileBtn(res.detector_profile);
        }

        function syncProfileBtn(prof) {
            const btn = document.getElementById('tab-profile');
            if (!btn) return;
            const labels = {
                'universal': '🧠 Universal 4585',
                'general_only': '📦 General COCO',
                'custom_only': '🎯 Fine-Tuned Only',
            };
            btn.textContent = labels[prof] || '🧠 Universal 4585';
        }

        async function toggleSpeedMode() {
            const r = await fetch('/api/speed_mode/toggle', {method:'POST'});
            const res = await r.json();
            syncSpeedBtn(res.speed_mode);
        }

        function syncSpeedBtn(mode) {
            const btn = document.getElementById('tab-speed');
            const badge = document.getElementById('math-mode-badge');
            if (btn) {
                if (mode === 'fluent') {
                    btn.textContent = '⚡ Fluent 30Hz';
                    btn.className = 'tab-btn active';
                } else {
                    btn.textContent = '🔬 Precision';
                    btn.className = 'tab-btn';
                }
            }
            if (badge) {
                badge.textContent = (mode === 'fluent')
                    ? 'FLUENT 30Hz (FP16 + STAGGERED)'
                    : 'PRECISION (FULL WORLD + DEPTH)';
            }
        }

        async function setViewMode(m) {
            await fetch('/api/view_mode/' + m, {method:'POST'});
            ['rgb', 'depth', 'split'].forEach(t => {
                const b = document.getElementById('tab-' + t);
                if (b) b.className = 'tab-btn' + (t === m ? ' active' : '');
            });
        }

        async function toggleOpt(opt) {
            const r = await fetch('/api/toggle/' + opt, {method:'POST'});
            const res = await r.json();
            const sk = document.getElementById('tab-skel');
            const fl = document.getElementById('tab-flow');
            if (sk) sk.className = 'tab-btn' + (res.show_skeleton ? ' active' : '');
            if (fl) fl.className = 'tab-btn' + (res.show_flow ? ' active' : '');
        }

        async function returnHome() {
            const r = await fetch('/api/slam/return_home', {method:'POST'});
            const res = await r.json();
            document.getElementById('nav-status-lbl').textContent = res.status;
        }

        async function openNavTarget() {
            const obj = prompt("Enter object to navigate to (e.g. bottle, chair, person):");
            if (obj) {
                const r = await fetch('/api/slam/navigate/' + encodeURIComponent(obj), {method:'POST'});
                const res = await r.json();
                document.getElementById('nav-status-lbl').textContent = res.status;
            }
        }

        async function toggleRLTraining() {
            const r = await fetch('/api/rl/toggle', {method:'POST'});
            const res = await r.json();
            const btn = document.getElementById('rl-toggle-btn');
            if (btn) btn.textContent = res.is_training ? '⏸ Pause RL Training' : '▶ Start RL Training';
        }

        async function sendManualMotor(act) {
            await fetch('/api/hardware/action', {
                method:'POST',
                headers:{'Content-Type':'application/json'},
                body: JSON.stringify({action: act})
            });
        }

        // Resilient Frame-by-Frame Loop with Zero Black-Screen Freezing
        (function startVideoLoop() {
            const canvas = document.getElementById('vcanvas');
            const ctx = canvas.getContext('2d');
            const badge = document.getElementById('stream-status');

            async function tick() {
                const t0 = performance.now();
                try {
                    if (currentMainTab === 'vision') {
                        const resp = await fetch('/api/frame.jpg?t=' + Date.now(), {cache: 'no-store'});
                        if (!resp.ok) throw new Error('HTTP ' + resp.status);
                        const blob = await resp.blob();
                        const bmp = await createImageBitmap(blob);
                        if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
                            canvas.width = bmp.width;
                            canvas.height = bmp.height;
                        }
                        ctx.drawImage(bmp, 0, 0);
                        bmp.close();
                        badge.style.display = 'none';
                    }
                    const elapsed = performance.now() - t0;
                    setTimeout(tick, Math.max(8, 25 - elapsed));
                } catch (e) {
                    badge.style.display = 'block';
                    badge.textContent = 'Connecting camera…';
                    setTimeout(tick, 200);
                }
            }
            tick();
        })();

        // SLAM & RL Render Loop
        (function startMapAndRLLoop() {
            const mCanvas = document.getElementById('mapcanvas');
            const mCtx = mCanvas.getContext('2d');
            const rCanvas = document.getElementById('rlcanvas');
            const rCtx = rCanvas.getContext('2d');

            async function tickSim() {
                try {
                    if (currentMainTab === 'slam') {
                        const resp = await fetch('/api/map.jpg?t=' + Date.now(), {cache: 'no-store'});
                        if (resp.ok) {
                            const blob = await resp.blob();
                            const bmp = await createImageBitmap(blob);
                            mCtx.drawImage(bmp, 0, 0, mCanvas.width, mCanvas.height);
                            bmp.close();
                        }
                    } else if (currentMainTab === 'rl') {
                        const resp = await fetch('/api/rl_sim.jpg?t=' + Date.now(), {cache: 'no-store'});
                        if (resp.ok) {
                            const blob = await resp.blob();
                            const bmp = await createImageBitmap(blob);
                            rCtx.drawImage(bmp, 0, 0, rCanvas.width, rCanvas.height);
                            bmp.close();
                        }
                    }
                } catch (e) {}
                setTimeout(tickSim, 60);
            }
            tickSim();
        })();

        // Live Telemetry Poller
        async function poll() {
            try {
                const [dR, sR, rR, mR] = await Promise.all([
                    fetch('/api/detections', {cache: 'no-store'}),
                    fetch('/api/slam/status', {cache: 'no-store'}),
                    fetch('/api/rl/status', {cache: 'no-store'}),
                    fetch('/api/memory', {cache: 'no-store'}),
                ]);
                const d = await dR.json();
                const s = await sR.json();
                const r = await rR.json();
                const m = await mR.json();

                if (d.server_id) {
                    if (seenServerId && seenServerId !== d.server_id) {
                        window.location.reload();
                        return;
                    }
                    seenServerId = d.server_id;
                }

                // FPS & Latency
                const aiHz = d.ai_hz || 0;
                const flowMs = d.flow_ms || 0;
                document.getElementById('fps-d').textContent =
                    d.fps.toFixed(1) + ' FPS | AI ' + aiHz.toFixed(1) + 'Hz';
                document.getElementById('ms-d').textContent =
                    'YOLO ' + d.yolo_ms.toFixed(0) + 'ms | Flow ' + flowMs.toFixed(1) + 'ms | Depth ' + d.depth_ms.toFixed(0) + 'ms';
                document.getElementById('obj-count').textContent = d.detections.length + ' live';
                latestTrackedCache = d.detections || [];
                if (d.speed_mode) syncSpeedBtn(d.speed_mode);
                if (d.detector_profile) syncProfileBtn(d.detector_profile);

                // Safety Bar
                const sb = document.getElementById('safety-bar');
                sb.className = 'safety-bar safety-' + d.safety.level;
                document.getElementById('safety-text').textContent = d.safety.headline;
                document.getElementById('steer-pill').textContent = d.safety.steering;

                // Live Detections List with Bayesian Belief & Liveness Badges
                const dl = document.getElementById('det-list');
                if (d.detections.length === 0) {
                    dl.innerHTML = '<li style="color:#64748b;font-size:11px;padding:8px;">Scanning visual scene…</li>';
                } else {
                    dl.innerHTML = d.detections.map(x => {
                        const p = Math.round(x.confidence * 100);
                        const bel = Math.round((x.belief !== undefined ? x.belief : x.confidence) * 100);
                        const isLive = x.is_live_human !== false;
                        const liveBadge = (x.label.toLowerCase() === 'person')
                            ? (isLive ? '<span class="liveness-live">LIVE 3D</span>' : '<span class="liveness-filter">FILTERED</span>')
                            : '';
                        const metricPill = '<span class="metric-pill">📏 ' + (x.dist_formatted || x.est_dist) + '</span>';
                        const poseTag = x.pose_action ? '<span class="badge b-purple">' + x.pose_action + '</span>' : '';

                        return '<li class="det-card">' +
                            '<div class="det-top">' +
                            '<span class="det-label">' + x.label + ' <span style="color:#64748b;font-size:10px;">#' + x.track_id + '</span></span>' +
                            liveBadge + poseTag +
                            '<span style="margin-left:auto;font-weight:700;color:#38bdf8;" title="Raw ' + p + '% / Bayesian Belief ' + bel + '%">B:' + bel + '%</span>' +
                            '</div>' +
                            '<div class="det-meta">' +
                            metricPill +
                            '<span>🧭 ' + x.screen_zone + ' · ' + x.motion + '</span>' +
                            '</div>' +
                            '</li>';
                    }).join('');
                }

                // Update CV Math & Failure Analyzer tab if open
                if (currentMainTab === 'math') {
                    const mtb = document.getElementById('math-tracks-body');
                    if (d.detections.length === 0) {
                        mtb.innerHTML = '<tr><td colspan="7" style="color:#64748b;padding:8px;">No active confirmed tracks…</td></tr>';
                    } else {
                        mtb.innerHTML = d.detections.map(x => {
                            const rawP = Math.round((x.confidence || 0) * 100);
                            const belP = Math.round((x.belief !== undefined ? x.belief : (x.confidence || 0)) * 100);
                            const vx = (x.vx !== undefined) ? x.vx.toFixed(1) : '0.0';
                            const vy = (x.vy !== undefined) ? x.vy.toFixed(1) : '0.0';
                            const rel = (x.depth_relief !== undefined) ? x.depth_relief.toFixed(3) : '—';
                            const r2 = (x.planarity !== undefined) ? x.planarity.toFixed(2) : '—';
                            const dz = (x.fg_bg_jump !== undefined) ? x.fg_bg_jump.toFixed(2) : '—';
                            const st = x.liveness_reason || (x.is_live_human ? 'LIVE' : 'FILTERED');
                            return '<tr style="border-bottom:1px solid #1a2138;">' +
                                '<td style="padding:5px;color:#f1f5f9;font-weight:600;">#' + x.track_id + ' ' + x.label + '</td>' +
                                '<td style="padding:5px;color:#38bdf8;">' + rawP + '% → <b>' + belP + '%</b></td>' +
                                '<td style="padding:5px;color:#cbd5e1;">(' + vx + ', ' + vy + ') px/s</td>' +
                                '<td style="padding:5px;color:#cbd5e1;">' + rel + '</td>' +
                                '<td style="padding:5px;color:' + ((x.planarity || 0) >= 0.9 ? '#f87171' : '#4ade80') + ';">' + r2 + '</td>' +
                                '<td style="padding:5px;color:#cbd5e1;">' + dz + '</td>' +
                                '<td style="padding:5px;color:#94a3b8;">' + st + '</td>' +
                                '</tr>';
                        }).join('');
                    }
                    const mal = document.getElementById('math-audit-log');
                    const logs = d.math_logs || [];
                    if (logs.length === 0) {
                        mal.innerHTML = '<div style="color:#64748b;">No liveness events recorded yet…</div>';
                    } else {
                        mal.innerHTML = logs.map(ev => {
                            const isRej = ev.decision === 'REJECT_SPOOF';
                            const col = isRej ? '#f87171' : '#4ade80';
                            return '<div style="padding:4px 8px;border-radius:6px;background:#0f1426;border-left:3px solid ' + col + ';">' +
                                '<span style="color:#64748b;">[' + ev.time + ']</span> ' +
                                '<b style="color:' + col + ';">' + ev.decision + '</b> ' +
                                '<span style="color:#f1f5f9;">' + ev.category + ' → ' + ev.label + '</span> ' +
                                '<span style="color:#94a3b8;">(conf=' + ev.conf + ', R²=' + ev.r2 + ', σZ=' + ev.relief + ', ΔZ=' + ev.dz + ') — ' + ev.reason + '</span>' +
                                '</div>';
                        }).join('');
                    }
                }

                // SLAM status
                document.getElementById('slam-pose-hud').textContent =
                    'Pose: (' + s.pose.x.toFixed(2) + 'm, ' + s.pose.y.toFixed(2) + 'm, ' + (s.pose.theta_deg).toFixed(0) + '°) | Landmarks: ' + s.landmarks.length;
                document.getElementById('nav-status-lbl').textContent = s.nav_status;

                // RL status
                document.getElementById('rl-ep-badge').textContent = 'EP ' + r.episodes;
                document.getElementById('rl-succ-rate').textContent = r.success_rate_pct.toFixed(1) + '%';
                document.getElementById('rl-epsilon').textContent = r.epsilon.toFixed(3);
                document.getElementById('rl-states').textContent = r.learned_states + ' rules';

                // Spatial Memory
                document.getElementById('mem-count').textContent = m.total_known + ' remembered';
                const ml = document.getElementById('mem-list');
                if (m.objects.length) {
                    ml.innerHTML = m.objects.slice(0, 5).map(o =>
                        '<div style="display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #1a1e33;">' +
                        '<span style="font-weight:600;color:#f1f5f9;">' + o.name + '</span>' +
                        '<span style="color:#64748b;">' + o.last_zone + ' · ' + o.last_est_dist + '</span>' +
                        '</div>'
                    ).join('');
                }

                if (currentMainTab === 'train') refreshTrainTab();

            } catch (e) {}
        }

        // ── Active Correction Loop & Unlimited Annotation Canvas Logic ───────
        let TC_CLASSES = ['keyboard', 'mouse', 'bottle', 'laptop', 'cell phone'];
        const TC_COLORS = ['#38bdf8', '#f59e0b', '#4ade80', '#c084fc', '#f43f5e', '#2dd4bf', '#fb923c', '#a78bfa'];
        let latestTrackedCache = [];
        let tcStagedId = null;
        let tcImg = null;
        let tcImgW = 1280, tcImgH = 720;
        let tcBoxes = []; // [{cls_id, label, x1, y1, x2, y2, source}]
        let tcDragging = null;

        function syncClassDropdown(classesArr) {
            if (!Array.isArray(classesArr) || !classesArr.length) return;
            const prev = document.getElementById('tc-class').value;
            TC_CLASSES = classesArr.slice();
            const sel = document.getElementById('tc-class');
            sel.innerHTML = TC_CLASSES.map((c, idx) => '<option value="' + idx + '">' + idx + ': ' + c + '</option>').join('');
            if (prev && parseInt(prev) < TC_CLASSES.length) sel.value = prev;
        }

        async function addUnlimitedClass() {
            const inp = document.getElementById('tc-new-cls');
            const v = (inp.value || '').trim();
            if (!v) return;
            const r = await fetch('/api/train/add_class', {
                method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({class: v})
            });
            const res = await r.json();
            if (res.ok) {
                inp.value = '';
                syncClassDropdown(res.classes);
                document.getElementById('tc-class').value = String(res.cls_id);
                refreshTrainTab();
            }
        }

        function boxDisplayName(b) {
            if (b.cls_id >= 0 && b.cls_id < TC_CLASSES.length) return TC_CLASSES[b.cls_id];
            return b.label || 'object';
        }

        function renderTrainCanvas() {
            const cvs = document.getElementById('train-canvas');
            const ctx = cvs.getContext('2d');
            ctx.clearRect(0, 0, cvs.width, cvs.height);
            if (!tcImg) return;
            ctx.drawImage(tcImg, 0, 0, cvs.width, cvs.height);
            const sx = cvs.width / Math.max(1, tcImgW);
            const sy = cvs.height / Math.max(1, tcImgH);

            tcBoxes.forEach((b, idx) => {
                const ci = Math.max(0, b.cls_id);
                const col = TC_COLORS[ci % TC_COLORS.length];
                const rx = b.x1 * sx, ry = b.y1 * sy, rw = (b.x2 - b.x1) * sx, rh = (b.y2 - b.y1) * sy;
                ctx.strokeStyle = col;
                ctx.lineWidth = 2;
                ctx.strokeRect(rx, ry, rw, rh);
                ctx.fillStyle = col;
                const tag = '#' + (idx + 1) + ' ' + boxDisplayName(b) + (b.source ? ' (' + b.source + ')' : '');
                ctx.fillRect(rx, Math.max(0, ry - 16), Math.min(cvs.width - rx, tag.length * 6.5 + 8), 16);
                ctx.fillStyle = '#090b12';
                ctx.font = 'bold 10px sans-serif';
                ctx.fillText(tag, rx + 4, Math.max(11, ry - 4));
            });

            if (tcDragging) {
                const col = TC_COLORS[parseInt(document.getElementById('tc-class').value || '0') % TC_COLORS.length];
                ctx.strokeStyle = col;
                ctx.setLineDash([4, 3]);
                ctx.strokeRect(tcDragging.x, tcDragging.y, tcDragging.w, tcDragging.h);
                ctx.setLineDash([]);
            }
            renderBoxPills();
        }

        function renderBoxPills() {
            const el = document.getElementById('tc-boxes-list');
            if (!tcStagedId) {
                el.innerHTML = '<span>Boxes on frame: click Grab Live Frame first</span>';
                return;
            }
            if (!tcBoxes.length) {
                el.innerHTML = '<span style="color:#fbbf24;">0 boxes (Hard Negative frame) — drag on image to draw a box</span>';
                return;
            }
            el.innerHTML = tcBoxes.map((b, i) => {
                const ci = Math.max(0, b.cls_id);
                const col = TC_COLORS[ci % TC_COLORS.length];
                return '<span style="background:#0d101d;border:1px solid ' + col + ';padding:2px 7px;border-radius:6px;display:inline-flex;gap:5px;align-items:center;">' +
                    '<a href="#" onclick="cycleBoxClass(' + i + ');return false;" style="color:' + col + ';text-decoration:none;font-weight:700;" title="Click to change class">#' + (i + 1) + ' ' + boxDisplayName(b) + '</a>' +
                    '<a href="#" onclick="removeBox(' + i + ');return false;" style="color:#f87171;text-decoration:none;">×</a>' +
                    '</span>';
            }).join('');
        }

        function cycleBoxClass(idx) {
            if (!tcBoxes[idx]) return;
            const cur = tcBoxes[idx].cls_id >= 0 ? tcBoxes[idx].cls_id : -1;
            tcBoxes[idx].cls_id = (cur + 1) % TC_CLASSES.length;
            tcBoxes[idx].label = TC_CLASSES[tcBoxes[idx].cls_id];
            tcBoxes[idx].source = 'human';
            renderTrainCanvas();
        }

        function removeBox(idx) {
            tcBoxes.splice(idx, 1);
            renderTrainCanvas();
        }

        // Click any object on live Vision Pro canvas -> Google Lens deep inspection!
        (function bindVisionLensClick() {
            const vc = document.getElementById('vcanvas');
            if (!vc) return;
            vc.style.cursor = 'pointer';
            vc.addEventListener('click', e => {
                const r = vc.getBoundingClientRect();
                const px = (e.clientX - r.left) * (vc.width / Math.max(1, r.width));
                const py = (e.clientY - r.top) * (vc.height / Math.max(1, r.height));
                let hitBox = null;
                for (const d of latestTrackedCache) {
                    const b = d.box || [];
                    if (b.length === 4 && px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]) {
                        hitBox = b;
                        break;
                    }
                }
                if (!hitBox) {
                    const hw = Math.round(vc.width * 0.2), hh = Math.round(vc.height * 0.25);
                    hitBox = [Math.max(0, Math.round(px - hw)), Math.max(0, Math.round(py - hh)),
                              Math.min(vc.width, Math.round(px + hw)), Math.min(vc.height, Math.round(py + hh))];
                }
                switchMainTab('lens');
                runLensScan(hitBox);
            });
        })();

        async function runLensScan(box) {
            document.getElementById('lens-vlm-box').innerHTML = '<span style="color:#38bdf8;">Scanning with CLIP + Qwen3-VL + Wikipedia…</span>';
            const r = await fetch('/api/lens/scan', {
                method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({box: box})
            });
            const res = await r.json();
            if (!res.ok) {
                document.getElementById('lens-vlm-box').textContent = res.msg || 'Scan failed.';
                return;
            }
            const v = res.vlm;
            if (v) {
                const isLiv = String(v.living_or_nonliving || '').toLowerCase().includes('living') && !String(v.living_or_nonliving || '').toLowerCase().includes('non');
                const pill = isLiv ? '<span class="liveness-live">LIVING</span>' : '<span class="metric-pill">NON-LIVING</span>';
                document.getElementById('lens-vlm-box').innerHTML =
                    '<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;"><b style="font-size:14px;color:#f1f5f9;">' + (v.object_name || res.query) + '</b>' + pill + ' <span class="badge b-purple">' + (v.category || '') + '</span></div>' +
                    '<div><b>OCR / Visible Text:</b> <span style="color:#fbbf24;">' + (v.visible_text_ocr || 'none') + '</span></div>' +
                    '<div><b>Structure & Material:</b> ' + (v.structure_and_material || '—') + '</div>' +
                    '<div style="margin-top:4px;color:#cbd5e1;">' + (v.summary || '') + '</div>';
            } else {
                document.getElementById('lens-vlm-box').innerHTML = '<b>Top Identification:</b> ' + res.query + ' (Qwen3-VL busy/offline; CLIP + Wiki active)';
            }

            const w = res.wikipedia;
            if (w && w.extract) {
                document.getElementById('lens-wiki-box').innerHTML =
                    '<div style="margin-bottom:4px;"><b style="color:#f1f5f9;">' + w.title + '</b> <span class="badge b-blue">' + (w.living_status || '') + '</span></div>' +
                    '<div style="color:#cbd5e1;">' + w.extract + '</div>' +
                    (w.url ? '<div style="margin-top:4px;"><a href="' + w.url + '" target="_blank" style="color:#38bdf8;">Open Wikipedia →</a></div>' : '');
            } else {
                document.getElementById('lens-wiki-box').textContent = 'No matching Wikipedia page found for "' + res.query + '".';
            }

            const mem = res.memory_matches || [];
            const tax = res.taxonomy_matches || [];
            document.getElementById('lens-clip-box').innerHTML =
                '<div style="margin-bottom:5px;color:#38bdf8;">Vector DB: ' + (res.total_visual_vectors || 0) + ' embeddings across ' + (res.total_concepts || 0) + ' concepts</div>' +
                (mem.length ? '<div style="margin-bottom:5px;"><b>Learned Memory:</b> ' + mem.map(m => m.label + ' (' + Math.round(m.similarity * 100) + '%)').join(' · ') + '</div>' : '') +
                '<div><b>CLIP Zero-Shot Taxonomy:</b><br>' + tax.map(t =>
                    '<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 6px;border-radius:4px;background:#0d101d;border:1px solid #222b46;">' +
                    t.concept + ' <b>' + Math.round(t.prob * 100) + '%</b> [' + (t.is_living ? 'LIVING' : 'NON-LIVING') + ']</span>'
                ).join('') + '</div>';
        }

        async function learnFromWeb() {
            const inp = document.getElementById('lens-web-topic');
            const topic = (inp.value || '').trim();
            if (!topic) return;
            const st = document.getElementById('lens-web-status');
            st.innerHTML = '<span style="color:#38bdf8;">Crawling Wikipedia + Wikimedia Commons + CLIP verifying "' + topic + '"…</span>';
            const r = await fetch('/api/lens/learn_web', {
                method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({topic: topic, max_images: 6})
            });
            const res = await r.json();
            if (res.ok) {
                inp.value = '';
                st.innerHTML = '<span style="color:#4ade80;">Learned <b>' + res.wiki_title + '</b> [' + res.living_status + '] — ' +
                    res.images_learned + ' web images verified & added to dataset + ' + res.vectors_embedded + ' CLIP vectors!</span>';
            } else {
                st.textContent = res.msg || 'Web learning failed.';
            }
        }

        (function bindTrainCanvas() {
            const cvs = document.getElementById('train-canvas');
            if (!cvs) return;
            let startX = 0, startY = 0, active = false;
            cvs.addEventListener('mousedown', e => {
                if (!tcStagedId) return;
                const r = cvs.getBoundingClientRect();
                startX = (e.clientX - r.left) * (cvs.width / r.width);
                startY = (e.clientY - r.top) * (cvs.height / r.height);
                active = true;
                tcDragging = {x: startX, y: startY, w: 0, h: 0};
            });
            cvs.addEventListener('mousemove', e => {
                if (!active) return;
                const r = cvs.getBoundingClientRect();
                const cx = (e.clientX - r.left) * (cvs.width / r.width);
                const cy = (e.clientY - r.top) * (cvs.height / r.height);
                tcDragging = {x: Math.min(startX, cx), y: Math.min(startY, cy), w: Math.abs(cx - startX), h: Math.abs(cy - startY)};
                renderTrainCanvas();
            });
            window.addEventListener('mouseup', () => {
                if (!active) return;
                active = false;
                if (tcDragging && tcDragging.w >= 10 && tcDragging.h >= 10) {
                    const sx = tcImgW / cvs.width, sy = tcImgH / cvs.height;
                    const cid = parseInt(document.getElementById('tc-class').value || '0');
                    tcBoxes.push({
                        cls_id: cid,
                        label: TC_CLASSES[cid],
                        x1: Math.round(tcDragging.x * sx),
                        y1: Math.round(tcDragging.y * sy),
                        x2: Math.round((tcDragging.x + tcDragging.w) * sx),
                        y2: Math.round((tcDragging.y + tcDragging.h) * sy),
                        source: 'human',
                    });
                }
                tcDragging = null;
                renderTrainCanvas();
            });
        })();

        async function stageLiveFrame() {
            const r = await fetch('/api/correct/stage', {method:'POST'});
            const res = await r.json();
            if (!res.ok) { alert(res.msg || 'No frame ready'); return; }
            tcStagedId = res.frame_id;
            tcImgW = res.width;
            tcImgH = res.height;
            tcBoxes = (res.proposals || []).map(p => ({...p, source: 'yolo_prop'}));
            const hint = document.getElementById('train-canvas-hint');
            if (hint) hint.style.display = 'none';
            const img = new Image();
            img.onload = () => { tcImg = img; renderTrainCanvas(); };
            img.src = '/api/correct/staged_img/' + encodeURIComponent(tcStagedId) + '?t=' + Date.now();
        }

        async function saveVerifiedSample(isNegative) {
            if (!tcStagedId) { alert('Grab a live frame first!'); return; }
            const payload = {
                frame_id: tcStagedId,
                boxes: isNegative ? [] : tcBoxes,
                condition: isNegative ? 'negative' : document.getElementById('tc-cond').value,
                mistake: isNegative ? 'hard_negative' : document.getElementById('tc-mistake').value,
                correction: document.getElementById('tc-note').value.trim(),
                split: document.getElementById('tc-split').value,
            };
            const r = await fetch('/api/correct/save', {
                method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)
            });
            const res = await r.json();
            if (res.ok) {
                tcStagedId = null; tcBoxes = []; tcImg = null;
                document.getElementById('tc-note').value = '';
                const hint = document.getElementById('train-canvas-hint');
                if (hint) { hint.style.display = 'block'; hint.textContent = res.msg; }
                renderTrainCanvas();
                refreshTrainTab();
            } else {
                alert(res.msg || 'Failed to save');
            }
        }

        async function startFineTune() {
            const r = await fetch('/api/train/start', {
                method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({epochs: 25})
            });
            const res = await r.json();
            document.getElementById('tc-train-status').textContent = res.msg || 'Started...';
            refreshTrainTab();
        }

        async function refreshTrainTab() {
            try {
                const r = await fetch('/api/train/status', {cache:'no-store'});
                const t = await r.json();
                if (t.classes) syncClassDropdown(t.classes);
                const sp = t.splits || {};
                document.getElementById('tc-total-badge').textContent = (t.total_images || 0) + ' imgs';
                document.getElementById('tc-n-train').textContent = sp.train || 0;
                document.getElementById('tc-n-val').textContent = sp.val || 0;
                document.getElementById('tc-n-test').textContent = sp.test || 0;
                document.getElementById('tc-n-neg').textContent = t.negative_images || 0;
                document.getElementById('tc-train-status').textContent = t.message || 'Ready.';

                const cb = t.class_box_counts || {};
                document.getElementById('tc-class-bars').innerHTML = Object.entries(cb).map(([k, v]) =>
                    '<div style="display:flex;justify-content:space-between;"><span>' + k + '</span><b style="color:#e2e8f0;">' + v + ' boxes</b></div>'
                ).join('');

                const bm = t.benchmark;
                const bb = document.getElementById('tc-bench-box');
                if (bm && bm.ok) {
                    const base = bm.baseline_coco_test || {};
                    const ftm = bm.finetuned_test_map || {};
                    const ftf = bm.finetuned_test_f1 || {};
                    bb.innerHTML =
                        '<div style="display:flex;justify-content:space-between;margin-bottom:4px;"><span>Untouched Pretrained (COCO ' + (base.model || 'yolo11m') + '):</span><b>F1=' + (base.f1 || 0) + ' (P=' + (base.precision || 0) + ', R=' + (base.recall || 0) + ')</b></div>' +
                        '<div style="display:flex;justify-content:space-between;color:#4ade80;"><span>Fine-Tuned Everyday (test/' + (ftm.test_images || ftf.images || 0) + ' imgs):</span><b>mAP50=' + (ftm.map50 || 0) + ' | F1=' + (ftf.f1 || 0) + ' (P=' + (ftf.precision || 0) + ', R=' + (ftf.recall || 0) + ')</b></div>';
                }

                const logs = t.correction_logs || [];
                const ll = document.getElementById('tc-log-list');
                if (logs.length) {
                    ll.innerHTML = logs.map(e =>
                        '<div style="background:#0d101d;padding:4px 7px;border-radius:5px;border-left:2px solid #38bdf8;">' +
                        '<b>' + e.image + '</b> [' + e.split + '/' + e.condition + '] · ' + e.mistake + ' → <span style="color:#4ade80;">' + e.correction + '</span>' +
                        '</div>'
                    ).join('');
                }
            } catch (e) {}
        }

        document.getElementById('cslider').addEventListener('input', async function() {
            document.getElementById('cval').textContent = this.value + '%';
            await fetch('/api/confidence/' + this.value);
        });

        async function addClass() {
            const inp = document.getElementById('new-class');
            const v = inp.value.trim();
            if (v) {
                await fetch('/api/class/add', {
                    method:'POST',
                    headers:{'Content-Type':'application/json'},
                    body: JSON.stringify({class: v})
                });
                inp.value = '';
            }
        }

        async function saveSnap() {
            await fetch('/api/snapshot', {method:'POST'});
            alert('Snapshot saved!');
        }

        setInterval(poll, 300);
        poll();
    </script>
</body>
</html>
"""


# ─── Frame Processing Helpers & Overlays ──────────────────────────────────────
def encode_view_jpeg(
    rgb_frame: np.ndarray | None,
    depth_frame: np.ndarray | None,
    mode: str,
) -> bytes | None:
    if rgb_frame is None:
        return None
    if mode == "depth" and depth_frame is not None:
        out = depth_frame
    elif mode == "split" and depth_frame is not None:
        h, w = rgb_frame.shape[:2]
        left = cv2.resize(rgb_frame, (w // 2, h // 2))
        right = cv2.resize(depth_frame, (w // 2, h // 2))
        cv2.putText(left, "RGB + 3D LIVENESS", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, "DEPTH ANYTHING V2", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        out = np.hstack([left, right])
    else:
        out = rgb_frame
    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return jpg.tobytes()


def get_current_jpeg() -> bytes | None:
    with state_lock:
        if latest_jpeg_bytes is not None:
            return latest_jpeg_bytes
        rgb_frame = latest_rgb_frame
        depth_frame = latest_depth_vis
        mode = view_mode
    return encode_view_jpeg(rgb_frame, depth_frame, mode)


def generate_frames():
    while True:
        jpg_bytes = get_current_jpeg()
        if jpg_bytes is None:
            time.sleep(0.02)
            continue
        header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
        yield header + jpg_bytes + b"\r\n"
        time.sleep(0.03)


# ─── Flask Endpoints ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    resp = Response(render_template_string(HTML_TEMPLATE), mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/frame.jpg")
def api_frame_jpg():
    jpg_bytes = get_current_jpeg()
    if jpg_bytes is None:
        return Response(status=503)
    resp = Response(jpg_bytes, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/video_feed")
def video_feed():
    resp = Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/map.jpg")
def api_map_jpg():
    bgr = slam_map.render_map_bgr(320)
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    resp = Response(jpg.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/rl_sim.jpg")
def api_rl_sim_jpg():
    bgr = rl_manager.render_sim_bgr(320)
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    resp = Response(jpg.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/detections")
def api_detections():
    with state_lock:
        dets = list(latest_tracked)
        safety = dict(latest_safety)
        flow_info = dict(latest_flow_info)
        math_logs = list(latest_math_logs)
    return jsonify({
        "server_id": SERVER_BOOT_ID,
        "detections": dets,
        "safety": safety,
        "flow": flow_info,
        "fps": fps_value,
        "ai_hz": ai_hz_val,
        "yolo_ms": yolo_ms_val,
        "depth_ms": depth_ms_val,
        "pose_ms": pose_ms_val,
        "flow_ms": flow_ms_val,
        "speed_mode": speed_mode,
        "detector_profile": fusion_detector.detector_profile if fusion_detector is not None else "universal",
        "math_logs": math_logs,
        "threshold": conf_threshold,
        "view_mode": view_mode,
        "show_skeleton": show_skeleton,
        "show_flow": show_flow,
    })


@app.route("/api/speed_mode/<mode>", methods=["POST"])
def api_speed_mode(mode: str):
    global speed_mode
    target = mode.lower().strip()
    if target == "toggle":
        target = "precision" if speed_mode == "fluent" else "fluent"
    if fusion_detector is not None:
        speed_mode = fusion_detector.set_speed_mode(target)
    elif target in ("fluent", "precision"):
        speed_mode = target
    return jsonify({"speed_mode": speed_mode})


@app.route("/api/slam/status")
def api_slam_status():
    landmarks_list = [
        {"name": lm.name, "track_id": lm.track_id, "x": lm.x, "y": lm.y, "conf": lm.confidence}
        for lm in slam_map.landmarks.values()
    ]
    return jsonify({
        "pose": {
            "x": round(slam_map.robot_x, 2),
            "y": round(slam_map.robot_y, 2),
            "theta_deg": round(math.degrees(slam_map.robot_theta), 1),
        },
        "landmarks": landmarks_list,
        "active_path_len": len(slam_map.active_path),
        "nav_status": slam_map.nav_status,
        "target": slam_map.target_name,
    })


@app.route("/api/slam/navigate/<obj_name>", methods=["POST"])
def api_slam_navigate(obj_name):
    ok = slam_map.navigate_to_object(obj_name)
    return jsonify({"success": ok, "status": slam_map.nav_status})


@app.route("/api/slam/return_home", methods=["POST"])
def api_slam_return_home():
    ok = slam_map.return_to_home()
    return jsonify({"success": ok, "status": slam_map.nav_status})


@app.route("/api/rl/status")
def api_rl_status():
    return jsonify(rl_manager.get_status())


@app.route("/api/rl/toggle", methods=["POST"])
def api_rl_toggle():
    if rl_manager.is_training:
        rl_manager.stop_learning()
    else:
        rl_manager.start_background_learning()
    return jsonify({"is_training": rl_manager.is_training})


@app.route("/api/hardware/action", methods=["POST"])
def api_hw_action():
    data = flask_request.get_json(silent=True) or {}
    act = data.get("action", "STOP")
    res = hardware_bridge.send_action(act)
    return jsonify(res)


@app.route("/api/view_mode/<mode>", methods=["POST"])
def set_view_mode_api(mode):
    global view_mode
    if mode in ("rgb", "depth", "split"):
        view_mode = mode
    return jsonify({"view_mode": view_mode})


@app.route("/api/toggle/<opt>", methods=["POST"])
def toggle_opt_api(opt):
    global show_skeleton, show_flow
    if opt == "skeleton":
        show_skeleton = not show_skeleton
    elif opt == "flow":
        show_flow = not show_flow
    return jsonify({"show_skeleton": show_skeleton, "show_flow": show_flow})


@app.route("/api/confidence/<int:val>")
def set_confidence(val):
    global conf_threshold
    conf_threshold = max(0.10, min(0.90, val / 100.0))
    return jsonify({"conf_threshold": conf_threshold})


@app.route("/api/class/add", methods=["POST"])
def add_class_api():
    data = flask_request.get_json(silent=True) or {}
    c = data.get("class", "").strip()
    if c:
        ok, updated = memory.add_class(c, from_auto=False)
        queue_classes_update(updated)
        return jsonify({"added": ok, "classes": updated})
    return jsonify({"added": False})


@app.route("/api/snapshot", methods=["POST"])
def take_snapshot():
    with state_lock:
        f = latest_rgb_frame.copy() if latest_rgb_frame is not None else None
    if f is not None:
        fname = f"robot_snap_{time.strftime('%H%M%S')}.jpg"
        cv2.imwrite(os.path.join(BASE_DIR, fname), f)
        return jsonify({"saved": fname})
    return jsonify({"error": "No frame"})


@app.route("/api/memory")
def api_memory():
    return jsonify(memory.snapshot_for_ui())


@app.route("/api/brain")
def api_brain():
    return jsonify(brain.get_state())


@app.route("/api/train/status")
def api_train_status():
    if fine_tuner is not None:
        return jsonify(fine_tuner.get_status())
    return jsonify({"state": "idle", "total_samples": 0, "has_custom_model": False, "message": "Ready"})


@app.route("/api/profile/<mode>", methods=["POST"])
def api_detector_profile(mode: str):
    if fusion_detector is None:
        return jsonify({"detector_profile": "universal"})
    cur = fusion_detector.detector_profile
    order = ["universal", "general_only", "custom_only"]
    if mode == "cycle":
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "universal"
    else:
        nxt = mode
    return jsonify({"detector_profile": fusion_detector.set_detector_profile(nxt)})


@app.route("/api/correct/stage", methods=["POST"])
def api_correct_stage():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized"})
    with state_lock:
        raw = latest_raw_frame.copy() if latest_raw_frame is not None else None
        preds = list(latest_tracked)
    if raw is None:
        return jsonify({"ok": False, "msg": "No live camera frame captured yet"})
    return jsonify(fine_tuner.stage_frame_for_review(raw, preds))


@app.route("/api/correct/staged_img/<frame_id>")
def api_correct_staged_img(frame_id: str):
    safe_id = os.path.basename(frame_id)
    p = os.path.join(BASE_DIR, "datasets", "everyday_objects", "images", "staging", f"{safe_id}.jpg")
    if not os.path.exists(p):
        return Response(status=404)
    with open(p, "rb") as f:
        data = f.read()
    resp = Response(data, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/correct/save", methods=["POST"])
def api_correct_save():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized"})
    data = flask_request.get_json(silent=True) or {}
    res = fine_tuner.save_verified_correction(
        frame_id=str(data.get("frame_id", "")),
        boxes=list(data.get("boxes", [])),
        condition=str(data.get("condition", "angle")),
        mistake=str(data.get("mistake", "missed_object")),
        correction=str(data.get("correction", "")),
        split_mode=str(data.get("split", "auto")),
    )
    return jsonify(res)


@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized"})
    data = flask_request.get_json(silent=True) or {}
    epochs = max(5, min(100, int(data.get("epochs", 20))))
    base_weights = str(data.get("base_weights", "yolo11m.pt"))
    return jsonify(fine_tuner.start_training(epochs=epochs, base_weights=base_weights))


@app.route("/api/train/add_class", methods=["POST"])
def api_train_add_class():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized"})
    data = flask_request.get_json(silent=True) or {}
    return jsonify(fine_tuner.add_class(str(data.get("class", ""))))


@app.route("/api/lens/status")
def api_lens_status():
    if lens_engine is None:
        return jsonify({"clip_ready": False, "total_visual_vectors": 0, "total_concepts": 0})
    return jsonify(lens_engine.get_summary())


@app.route("/api/lens/scan", methods=["POST"])
def api_lens_scan():
    if lens_engine is None:
        return jsonify({"ok": False, "msg": "Google Lens engine initializing…"})
    data = flask_request.get_json(silent=True) or {}
    box = data.get("box")
    with state_lock:
        raw = latest_raw_frame.copy() if latest_raw_frame is not None else None
    if raw is None:
        return jsonify({"ok": False, "msg": "No live frame available yet"})
    if box == "center":
        h, w = raw.shape[:2]
        box = [int(w * 0.25), int(h * 0.18), int(w * 0.75), int(h * 0.82)]
    return jsonify(lens_engine.lens_inspect(raw, box=box, use_vlm=True))


@app.route("/api/lens/learn_web", methods=["POST"])
def api_lens_learn_web():
    if fine_tuner is None or lens_engine is None:
        return jsonify({"ok": False, "msg": "System initializing…"})
    data = flask_request.get_json(silent=True) or {}
    topic = str(data.get("topic", "")).strip()
    max_imgs = max(2, min(12, int(data.get("max_images", 6))))
    return jsonify(fine_tuner.learn_topic_from_web(topic, max_images=max_imgs))


# ─── Ultra-Smooth Asynchronous Vision & Robotics Architecture ────────────────
def main():
    global fusion_detector, fine_tuner, lens_engine, depth_est, pose_expr, flow_tracker, reid_gallery, tracker
    global latest_raw_frame, latest_rgb_frame, latest_depth_vis, latest_depth_map, latest_jpeg_bytes
    global latest_tracked, latest_safety, latest_flow_info
    global fps_value, ai_hz_val, yolo_ms_val, depth_ms_val, pose_ms_val, flow_ms_val, running

    print("=" * 72)
    print("  🤖 ROBOT VISION & AUTONOMOUS AGENT CONSOLE — PRO 30+ FPS ENGINE")
    print("=" * 72)

    # Start HTTP server immediately so port 5050 is available instantly
    from werkzeug.serving import make_server

    def start_http(host_addr):
        try:
            srv = make_server(host_addr, 5050, app, threaded=True)
            srv.serve_forever()
        except Exception as e:
            print(f"[HTTP] {host_addr}:5050 notice: {e}")

    threading.Thread(target=start_http, args=("0.0.0.0",), daemon=True).start()
    threading.Thread(target=start_http, args=("127.0.0.1",), daemon=True).start()
    threading.Thread(target=start_http, args=("::1",), daemon=True).start()

    print("\n  🌐 Web Console Ready Instantly: http://localhost:5050\n")

    device = "mps"
    lens_engine = GoogleLensEngine(base_dir=BASE_DIR, device=device)
    fusion_detector = FusionDetector(
        base_dir=BASE_DIR,
        initial_custom_classes=memory.get_classes(),
        imgsz=INPUT_SIZE,
        device=device,
        speed_mode=speed_mode,
    )
    fine_tuner = CustomFineTuner(
        base_dir=BASE_DIR,
        on_model_ready=on_custom_model_trained,
        lens_engine=lens_engine,
        on_classes_changed=queue_classes_update,
    )
    depth_est = DepthEstimator(device=device)
    pose_expr = HumanPoseAndExpressions(BASE_DIR, device=device)
    flow_tracker = OpticalFlowTracker(flow_width=640, max_corners=120)
    reid_gallery = VisualReIDGallery(max_entries=48)
    tracker = ObjectTracker(max_missed_frames=12)

    # Automatically start RL agent continuous learning in background
    rl_manager.start_background_learning()
    brain.start(provide_brain_inputs)

    print("[Camera] Opening AVFoundation camera 0...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("ERROR: Cannot open camera! Please verify macOS Camera permissions.")
        sys.exit(1)
    print("[Camera] Camera open and streaming at 1280x720!")

    # Shared queues/flags for asynchronous workers & generation-stamped lag compensation
    async_lock = threading.Lock()
    latest_capture_frame: np.ndarray | None = None
    processed_dets_buffer: list[dict] = []
    processed_depth_map: np.ndarray | None = None
    processed_pose_data: dict = {"poses": [], "faces": []}
    cum_flow_x = 0.0
    cum_flow_y = 0.0
    dets_snap_x = 0.0
    dets_snap_y = 0.0
    ai_gen_id = 0
    capture_seq = 0
    last_consumed_capture_seq = -1

    # ── Background AI Inference Worker Thread ────────────────────────────────
    # Runs time-sliced AI inference (YOLO11m FP16, staggered World/Depth/Pose)
    # without ever stalling the 30 FPS Optical-Flow + Kalman tracker loop.
    def ai_inference_worker():
        nonlocal processed_dets_buffer, processed_depth_map, processed_pose_data
        nonlocal ai_gen_id, dets_snap_x, dets_snap_y, last_consumed_capture_seq
        global yolo_ms_val, depth_ms_val, pose_ms_val, ai_hz_val
        ai_frame_idx = 0
        prev_ai_t = time.time()

        while running:
            work_frame = None
            snap_x = 0.0
            snap_y = 0.0
            with async_lock:
                if latest_capture_frame is not None and capture_seq != last_consumed_capture_seq:
                    work_frame = latest_capture_frame.copy()
                    last_consumed_capture_seq = capture_seq
                    snap_x = cum_flow_x
                    snap_y = cum_flow_y

            if work_frame is None:
                time.sleep(0.005)
                continue

            h, w = work_frame.shape[:2]
            ai_frame_idx += 1
            is_fluent = (speed_mode == "fluent")

            # 1. Time-sliced Depth Estimation
            td0 = time.time()
            depth_period = 3 if is_fluent else 2
            if processed_depth_map is None or (ai_frame_idx % depth_period == 1):
                d_map = depth_est.estimate(work_frame)
                with async_lock:
                    processed_depth_map = d_map
                depth_ms_val = (time.time() - td0) * 1000.0
            else:
                d_map = processed_depth_map

            # 2. Time-sliced Pose & Facial Landmark Analysis
            tp0 = time.time()
            run_pose_now = (ai_frame_idx % 2 == 1) if is_fluent else True
            run_face_now = (ai_frame_idx % 4 == 1) if is_fluent else (ai_frame_idx % 2 == 1)
            if run_pose_now or run_face_now:
                pf = pose_expr.analyze(
                    work_frame,
                    run_pose=run_pose_now,
                    run_face=run_face_now,
                )
                with async_lock:
                    if run_pose_now:
                        processed_pose_data["poses"] = pf.get("poses", [])
                    if run_face_now:
                        processed_pose_data["faces"] = pf.get("faces", [])
                pose_ms_val = (time.time() - tp0) * 1000.0

            # 3. Universal 5-Way Fused Detection + CLIP Lens Vector Memory
            ty0 = time.time()
            run_world_now = (ai_frame_idx % 3 == 0) if is_fluent else True
            raw_dets = fusion_detector.detect(
                work_frame,
                conf_threshold=conf_threshold,
                memory=memory,
                reid_gallery=reid_gallery,
                run_world=run_world_now,
                lens_engine=lens_engine,
            )
            yolo_ms_val = (time.time() - ty0) * 1000.0

            # 4. Multi-Modal 3D Liveness & Anti-False-Positive Filter
            # Evaluates plane R^2 planarity (even tilted photos), depth relief, FG-BG step,
            # keypoint anatomy, reflection glare, and sitting posture.
            filtered_dets = []
            math_events = []
            ts_str = time.strftime("%H:%M:%S")
            for d in raw_dets:
                lbl = d["label"].lower().strip()
                if lbl == "person":
                    box_delta = flow_tracker.predict_box_delta(d["box"])
                    f_mag = math.hypot(box_delta[0], box_delta[1]) if box_delta is not None else None
                    l_res = liveness_verifier.verify_person(
                        d["box"], d_map, work_frame, processed_pose_data, flow_mag=f_mag
                    )
                    d["is_live_human"] = l_res.is_live_human
                    d["pose_action"] = l_res.action_pose
                    d["liveness_score"] = l_res.liveness_score
                    d["depth_relief"] = l_res.depth_relief
                    d["planarity"] = l_res.planarity
                    d["fg_bg_jump"] = l_res.fg_bg_jump
                    d["liveness_reason"] = l_res.reason
                    if not l_res.is_live_human:
                        # Reclassify hung shirts, reflections, or 2D photos to prevent false "person" alerts!
                        d["label"] = l_res.reclassified_label
                        d["raw_label"] = l_res.category.lower()
                        math_events.append({
                            "time": ts_str,
                            "decision": "REJECT_SPOOF",
                            "category": l_res.category,
                            "label": d["label"],
                            "conf": round(float(d["confidence"]), 2),
                            "relief": round(l_res.depth_relief, 3),
                            "r2": round(l_res.planarity, 2),
                            "dz": round(l_res.fg_bg_jump, 2),
                            "reason": l_res.reason,
                        })
                    elif ai_frame_idx % 4 == 0:
                        math_events.append({
                            "time": ts_str,
                            "decision": "ACCEPT_LIVE",
                            "category": l_res.category,
                            "label": l_res.action_pose or "person",
                            "conf": round(float(d["confidence"]), 2),
                            "relief": round(l_res.depth_relief, 3),
                            "r2": round(l_res.planarity, 2),
                            "dz": round(l_res.fg_bg_jump, 2),
                            "reason": l_res.reason,
                        })
                else:
                    d.setdefault("is_live_human", True)
                    d.setdefault("liveness_score", 1.0)
                    d.setdefault("depth_relief", 0.0)
                    d.setdefault("planarity", 0.0)
                    d.setdefault("fg_bg_jump", 0.0)
                    d.setdefault("liveness_reason", "object")
                filtered_dets.append(d)

            # 5. Continuous Calibrated Metric Depth
            for d in filtered_dets:
                d_info = depth_est.sample_box_depth(
                    d_map, d["box"], w, h, label=d["label"], action_pose=d.get("pose_action", "")
                )
                d.update(d_info)

            now_ai_t = time.time()
            dt_ai = max(1e-3, now_ai_t - prev_ai_t)
            prev_ai_t = now_ai_t
            inst_hz = 1.0 / dt_ai
            ai_hz_val = inst_hz if ai_hz_val <= 0.1 else (0.75 * ai_hz_val + 0.25 * inst_hz)

            with async_lock:
                processed_dets_buffer = filtered_dets
                dets_snap_x = snap_x
                dets_snap_y = snap_y
                ai_gen_id += 1

            if math_events:
                with state_lock:
                    for ev in math_events:
                        latest_math_logs.appendleft(ev)

            # Small yield to prevent CPU/MPS starvation of the 30 FPS camera loop
            time.sleep(0.002)

    ai_thread = threading.Thread(target=ai_inference_worker, daemon=True)
    ai_thread.start()

    # ── Fast Camera Streaming & Kalman/Flow Tracking Loop (Solid 30+ FPS) ────
    fps_count = 0
    fps_timer = time.time()
    frame_idx = 0
    last_ai_gen = -1

    try:
        while running:
            t_frame_start = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            frame_idx += 1

            # 1. Ultra-fast Optical Flow Feature Tracking (2-3ms CPU)
            tf0 = time.time()
            active_boxes = [list(t["box"]) for t in latest_tracked]
            flow_info = flow_tracker.update(frame, active_boxes=active_boxes)
            flow_ms_val = (time.time() - tf0) * 1000.0

            with async_lock:
                cum_flow_x += float(flow_info.get("cam_dx", 0.0))
                cum_flow_y += float(flow_info.get("cam_dy", 0.0))
                latest_capture_frame = frame
                capture_seq = frame_idx
                cur_gen = ai_gen_id
                is_new_ai = (cur_gen != last_ai_gen)
                if is_new_ai:
                    raw_batch = [dict(d, box=list(d["box"])) for d in processed_dets_buffer]
                    lag_dx = cum_flow_x - dets_snap_x
                    lag_dy = cum_flow_y - dets_snap_y
                    last_ai_gen = cur_gen
                else:
                    raw_batch = []
                    lag_dx = 0.0
                    lag_dy = 0.0
                curr_depth_map = processed_depth_map
                curr_pose_data = dict(processed_pose_data)

            # Latency compensation: warp fresh AI detections forward across the time
            # spent inside MPS inference using accumulated camera Optical Flow.
            if is_new_ai and raw_batch and (abs(lag_dx) > 0.5 or abs(lag_dy) > 0.5):
                if abs(lag_dx) < w * 0.25 and abs(lag_dy) < h * 0.25:
                    idx_dx = int(round(lag_dx))
                    idx_dy = int(round(lag_dy))
                    for d in raw_batch:
                        bx1, by1, bx2, by2 = d["box"]
                        bw_b, bh_b = bx2 - bx1, by2 - by1
                        nx1 = max(0, min(w - max(2, bw_b), bx1 + idx_dx))
                        ny1 = max(0, min(h - max(2, bh_b), by1 + idx_dy))
                        d["box"] = [nx1, ny1, min(w, nx1 + bw_b), min(h, ny1 + bh_b)]

            # 2. Multi-Object Kalman + Bayesian Tracking & Danger Collision Engine
            # Only match/update detections on new AI batches; inter-frames propagate cleanly via Kalman+Flow!
            tracked, safety, departed = tracker.update(
                raw_batch,
                w,
                h,
                bgr_frame=frame,
                flow_tracker=flow_tracker,
                reid_gallery=reid_gallery,
                is_new_ai_batch=is_new_ai,
            )
            if is_new_ai:
                memory.record_tracked_frame(tracked, safety, departed)

            # 3. SLAM Odometry & Depth Raycasting
            if curr_depth_map is not None and (frame_idx % 3 == 0):
                slam_map.integrate_depth_scan(curr_depth_map)
                slam_map.update_landmarks(tracked, frame_w=w)

            # Step autonomous navigation path if active
            nav_ctrl = slam_map.step_navigation()
            if nav_ctrl["action"] != "STOP" and nav_ctrl["action"] != "ARRIVED":
                hardware_bridge.send_action(nav_ctrl["action"])

            # 4. Render Clean Overlays
            annotated = frame.copy()
            pulse_on = (frame_idx % 8) < 5
            flow_tracker.draw_overlay(annotated, show_points=show_flow)
            draw_pose_and_face_overlay(annotated, curr_pose_data, show_skeleton=show_skeleton)
            draw_tracked_overlay(annotated, tracked, safety, pulse_on=pulse_on)

            # Colorized Depth Map
            depth_view = None
            if view_mode != "rgb" and curr_depth_map is not None:
                depth_view = depth_est.colorize(curr_depth_map, w, h)
                draw_tracked_overlay(depth_view, tracked, safety, pulse_on=pulse_on)

            # Measure & smooth FPS
            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            hud = (
                f"FPS:{fps_value:.1f} | AI:{ai_hz_val:.1f}Hz | "
                f"YOLO:{yolo_ms_val:.0f}ms | Flow:{flow_ms_val:.1f}ms | "
                f"Mode:{speed_mode.upper()} | Obj:{len(tracked)}"
            )
            (htw, hth), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            cv2.rectangle(annotated, (8, h - hth - 16), (18 + htw, h - 6), (12, 16, 28), -1)
            cv2.putText(annotated, hud, (13, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (74, 222, 128), 1, cv2.LINE_AA)

            encoded_jpg = encode_view_jpeg(annotated, depth_view, view_mode)

            with state_lock:
                latest_raw_frame = frame
                latest_rgb_frame = annotated
                latest_depth_vis = depth_view
                latest_depth_map = curr_depth_map
                latest_jpeg_bytes = encoded_jpg
                latest_tracked = tracked
                latest_safety = safety
                latest_flow_info = flow_info

            # Sleep slightly to match camera 30 FPS timing
            loop_dur = time.time() - t_frame_start
            wait_time = max(0.002, (1.0 / 30.0) - loop_dur)
            time.sleep(wait_time)

    except KeyboardInterrupt:
        print("\nShutting down robot vision...")
    finally:
        running = False
        rl_manager.stop_learning()
        brain.stop()
        memory.save()
        cap.release()
        print("Memory saved. System offline.")


if __name__ == "__main__":
    main()
