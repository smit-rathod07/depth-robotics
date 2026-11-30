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

INPUT_SIZE = 512
CAMERA_INDEX = 0
SERVER_BOOT_ID = str(int(time.time()))


# ─── Shared Runtime State & Engines ──────────────────────────────────────────
memory = SpatialMemory(MEMORY_FILE)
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
latest_tracked: list[dict] = []
latest_safety: dict = {
    "level": "SAFE",
    "headline": "Vision System Initializing…",
    "steering": "FORWARD OK",
    "closest_dist": None,
    "danger_count": 0,
    "caution_count": 0,
}

active_ui_tab = "vision"  # "vision" | "slam" | "rl" | "hardware"
view_mode = "rgb"         # "rgb" | "depth" | "split"
show_skeleton = True
show_flow = True
conf_threshold = 0.25
fps_value = 0.0
yolo_ms_val = 0.0
depth_ms_val = 0.0
pose_ms_val = 0.0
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
                <canvas id="vcanvas"></canvas>
                <div id="stream-status" style="position:absolute;bottom:20px;right:22px;background:rgba(15,23,42,0.9);color:#94a3b8;padding:6px 14px;border-radius:999px;font-size:11px;border:1px solid #334155;">Connecting camera…</div>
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
            ['v', 's', 'r', 'h'].forEach(k => {
                const b = document.getElementById('tab-' + k);
                if (b) b.className = 'mtab-btn' + ((tab[0] === k) ? ' active' : '');
            });

            document.getElementById('vision-container').style.display = (tab === 'vision') ? 'flex' : 'none';
            document.getElementById('slam-container').style.display = (tab === 'slam') ? 'flex' : 'none';
            document.getElementById('rl-container').style.display = (tab === 'rl') ? 'flex' : 'none';
            document.getElementById('hw-container').style.display = (tab === 'hardware') ? 'flex' : 'none';
            document.getElementById('view-mode-tabs').style.display = (tab === 'vision') ? 'flex' : 'none';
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
                document.getElementById('fps-d').textContent = d.fps.toFixed(1) + ' FPS';
                document.getElementById('ms-d').textContent =
                    'YOLO ' + d.yolo_ms.toFixed(0) + 'ms | Depth ' + d.depth_ms.toFixed(0) + 'ms';
                document.getElementById('obj-count').textContent = d.detections.length + ' live';

                // Safety Bar
                const sb = document.getElementById('safety-bar');
                sb.className = 'safety-bar safety-' + d.safety.level;
                document.getElementById('safety-text').textContent = d.safety.headline;
                document.getElementById('steer-pill').textContent = d.safety.steering;

                // Live Detections List with Liveness Badges & Metric Distance
                const dl = document.getElementById('det-list');
                if (d.detections.length === 0) {
                    dl.innerHTML = '<li style="color:#64748b;font-size:11px;padding:8px;">Scanning visual scene…</li>';
                } else {
                    dl.innerHTML = d.detections.map(x => {
                        const p = Math.round(x.confidence * 100);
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
                            '<span style="margin-left:auto;font-weight:700;color:#38bdf8;">' + p + '%</span>' +
                            '</div>' +
                            '<div class="det-meta">' +
                            metricPill +
                            '<span>🧭 ' + x.screen_zone + ' · ' + x.motion + '</span>' +
                            '</div>' +
                            '</li>';
                    }).join('');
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
def get_current_jpeg() -> bytes | None:
    with state_lock:
        rgb_frame = latest_rgb_frame
        depth_frame = latest_depth_vis
        mode = view_mode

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

    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 84])
    return jpg.tobytes()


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
    return jsonify({
        "server_id": SERVER_BOOT_ID,
        "detections": dets,
        "safety": safety,
        "flow": flow_info,
        "fps": fps_value,
        "yolo_ms": yolo_ms_val,
        "depth_ms": depth_ms_val,
        "pose_ms": pose_ms_val,
        "threshold": conf_threshold,
        "view_mode": view_mode,
        "show_skeleton": show_skeleton,
        "show_flow": show_flow,
    })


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


# ─── Ultra-Smooth Asynchronous Vision & Robotics Architecture ────────────────
def main():
    global fusion_detector, fine_tuner, depth_est, pose_expr, flow_tracker, reid_gallery, tracker
    global latest_raw_frame, latest_rgb_frame, latest_depth_vis, latest_depth_map
    global latest_tracked, latest_safety, latest_flow_info
    global fps_value, yolo_ms_val, depth_ms_val, pose_ms_val, running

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
    fusion_detector = FusionDetector(
        base_dir=BASE_DIR,
        initial_custom_classes=memory.get_classes(),
        imgsz=INPUT_SIZE,
        device=device,
    )
    fine_tuner = CustomFineTuner(base_dir=BASE_DIR, on_model_ready=on_custom_model_trained)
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

    # Shared queues/flags for asynchronous workers
    async_lock = threading.Lock()
    latest_capture_frame: np.ndarray | None = None
    processed_dets_buffer: list[dict] = []
    processed_depth_map: np.ndarray | None = None
    processed_pose_data: dict = {"poses": [], "faces": []}
    has_new_frame_for_ai = False

    # ── Background AI Inference Worker Thread ────────────────────────────────
    # Runs the heavier models (YOLO11m, Depth Anything V2, Pose, Liveness)
    # without stalling the 30 FPS camera streamer!
    def ai_inference_worker():
        nonlocal processed_dets_buffer, processed_depth_map, processed_pose_data
        global yolo_ms_val, depth_ms_val, pose_ms_val
        ai_frame_idx = 0

        while running:
            work_frame = None
            with async_lock:
                if latest_capture_frame is not None:
                    work_frame = latest_capture_frame.copy()

            if work_frame is None:
                time.sleep(0.01)
                continue

            h, w = work_frame.shape[:2]
            ai_frame_idx += 1

            # 1. Depth Estimation (every 2nd inference cycle)
            td0 = time.time()
            if processed_depth_map is None or (ai_frame_idx % 2 == 0):
                d_map = depth_est.estimate(work_frame)
                with async_lock:
                    processed_depth_map = d_map
            else:
                d_map = processed_depth_map
            depth_ms_val = (time.time() - td0) * 1000.0

            # 2. Pose & Facial Landmark Analysis
            tp0 = time.time()
            pf = pose_expr.analyze(
                work_frame,
                run_pose=True,
                run_face=(ai_frame_idx % 2 == 0),
            )
            with async_lock:
                if pf.get("poses"):
                    processed_pose_data["poses"] = pf["poses"]
                if pf.get("faces"):
                    processed_pose_data["faces"] = pf["faces"]
            pose_ms_val = (time.time() - tp0) * 1000.0

            # 3. Triple-Fused Detection
            ty0 = time.time()
            raw_dets = fusion_detector.detect(
                work_frame, conf_threshold=conf_threshold, memory=memory, reid_gallery=reid_gallery
            )
            yolo_ms_val = (time.time() - ty0) * 1000.0

            # 4. Multi-Modal 3D Liveness & Anti-False-Positive Filter
            # Evaluates depth relief, keypoint anatomy, reflection glare, and sitting posture
            filtered_dets = []
            for d in raw_dets:
                lbl = d["label"].lower().strip()
                if lbl == "person":
                    l_res = liveness_verifier.verify_person(
                        d["box"], d_map, work_frame, processed_pose_data
                    )
                    d["is_live_human"] = l_res.is_live_human
                    d["pose_action"] = l_res.action_pose
                    d["liveness_score"] = l_res.liveness_score
                    if not l_res.is_live_human:
                        # Reclassify hung shirts or 2D photos to prevent false "person" alerts!
                        d["label"] = l_res.reclassified_label
                        d["raw_label"] = l_res.category.lower()
                    filtered_dets.append(d)
                else:
                    filtered_dets.append(d)

            # 5. Continuous Calibrated Metric Depth
            for d in filtered_dets:
                d_info = depth_est.sample_box_depth(
                    d_map, d["box"], w, h, label=d["label"], action_pose=d.get("pose_action", "")
                )
                d.update(d_info)

            with async_lock:
                processed_dets_buffer = filtered_dets

            # Small yield to prevent CPU/MPS throttling
            time.sleep(0.005)

    ai_thread = threading.Thread(target=ai_inference_worker, daemon=True)
    ai_thread.start()

    # ── Fast Camera Streaming & Tracking Loop (Solid 30+ FPS) ────────────────
    fps_count = 0
    fps_timer = time.time()
    frame_idx = 0

    try:
        while running:
            t_frame_start = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            frame_idx += 1

            # Push latest frame to AI worker
            with async_lock:
                latest_capture_frame = frame
                curr_dets = list(processed_dets_buffer)
                curr_depth_map = processed_depth_map
                curr_pose_data = dict(processed_pose_data)

            # 1. Ultra-fast Optical Flow Feature Tracking (2-3ms CPU)
            active_boxes = [d["box"] for d in curr_dets]
            flow_info = flow_tracker.update(frame, active_boxes=active_boxes)

            # 2. Multi-Object Tracking & Danger Collision Engine
            tracked, safety, departed = tracker.update(
                curr_dets, w, h, bgr_frame=frame, flow_tracker=flow_tracker, reid_gallery=reid_gallery
            )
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

            hud = f"FPS:{fps_value:.1f} | Fusion:{yolo_ms_val:.0f}ms | Depth:{depth_ms_val:.0f}ms | 3D Liveness: ACTIVE | Obj:{len(tracked)}"
            (htw, hth), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            cv2.rectangle(annotated, (8, h - hth - 16), (18 + htw, h - 6), (12, 16, 28), -1)
            cv2.putText(annotated, hud, (13, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (74, 222, 128), 1, cv2.LINE_AA)

            with state_lock:
                latest_raw_frame = frame
                latest_rgb_frame = annotated
                latest_depth_vis = depth_view
                latest_depth_map = curr_depth_map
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
