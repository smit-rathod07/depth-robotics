"""
Robot Vision Console — Fast Detection, Depth, Tracking, Danger & Spatial Memory
================================================================================
http://localhost:5050

Integrates:
  1. YOLO-World (MPS GPU)        — Fast open-vocabulary rectangular bounding boxes
  2. Depth Anything V2 (MPS GPU) — Real-time monocular depth & object closeness
  3. Object Tracker & Danger     — Tracks motion direction, approaching objects, & collision alerts
  4. Spatial Memory & Brain      — Remembers where objects were seen, learns fixes,
                                   runs Ollama (moondream + qwen3:4b), & answers memory Q&A
"""

import os
import sys
import threading
import time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request as flask_request
from custom_trainer import CustomFineTuner
from detector_fusion import FusionDetector
from flow_reid import OpticalFlowTracker, VisualReIDGallery
from memory_brain import OllamaBrain, SpatialMemory
from pose_expressions import HumanPoseAndExpressions, draw_pose_and_face_overlay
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
DEPTH_EVERY_N_FRAMES = 4  # Depth Anything V2 every 4th frame (~4-5 Hz depth, smooth video)
SERVER_BOOT_ID = str(int(time.time()))


# ─── Shared Runtime State ───────────────────────────────────────
memory = SpatialMemory(MEMORY_FILE)
fusion_detector: FusionDetector | None = None
fine_tuner: CustomFineTuner | None = None

state_lock = threading.Lock()
latest_raw_frame: np.ndarray | None = None
latest_rgb_frame: np.ndarray | None = None
latest_depth_vis: np.ndarray | None = None
latest_depth_map: np.ndarray | None = None
latest_tracked: list[dict] = []
latest_safety: dict = {
    "level": "SAFE",
    "headline": "Initializing robot vision…",
    "steering": "HOLD",
    "closest_dist": None,
    "danger_count": 0,
    "caution_count": 0,
}

view_mode = "rgb"       # "rgb" | "depth" | "split"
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


# ─── Flask Web App ──────────────────────────────────────────────
app = Flask(__name__)

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robot Vision Console — Detection, Depth & Danger</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif;
            background: #090a10; color: #e2e8f0; min-height: 100vh;
        }
        .header {
            background: linear-gradient(135deg, #111326, #18213d);
            padding: 10px 18px;
            display: flex; align-items: center; justify-content: space-between;
            border-bottom: 1px solid #262a48; gap: 12px; flex-wrap: wrap;
        }
        .title-wrap { display:flex; align-items:center; gap:10px; }
        .header h1 {
            font-size: 16px; font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #a855f7);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .view-tabs { display:flex; gap:4px; background:#0d0f1d; padding:3px; border-radius:8px; border:1px solid #262b4d; }
        .tab-btn {
            background: transparent; color: #94a3b8; border:none; border-radius:6px;
            padding: 4px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
        }
        .tab-btn.active { background: #2563eb; color: #fff; }
        .stats { display:flex; gap:12px; font-size:12px; align-items:center; }
        .stat { display:flex; align-items:center; gap:5px; }
        .dot { width:8px; height:8px; border-radius:50%; background:#22c55e; animation:pulse 2s infinite; }
        .dot.analyzing { background:#f59e0b; }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.35} }

        .safety-bar {
            padding: 8px 18px;
            display: flex; align-items: center; justify-content: space-between;
            font-size: 13px; font-weight: 700;
            border-bottom: 1px solid #222642;
            transition: background 0.2s;
        }
        .safety-SAFE    { background: rgba(22, 163, 74, 0.16); color: #4ade80; }
        .safety-CAUTION { background: rgba(234, 179, 8, 0.22); color: #facc15; }
        .safety-DANGER  { background: rgba(220, 38, 38, 0.35); color: #fecaca; animation: flash 0.8s infinite; }
        @keyframes flash { 0%,100%{background:rgba(220,38,38,0.42)} 50%{background:rgba(220,38,38,0.2)} }
        .steer-pill {
            padding: 3px 10px; border-radius: 999px; font-size: 11px;
            background: rgba(0,0,0,0.35); border: 1px solid currentColor;
        }

        .main { display:grid; grid-template-columns:1fr 430px; height:calc(100vh - 86px); }
        .video-panel {
            background:#0b0e17; padding:12px; display:flex; align-items:center;
            justify-content:center; overflow:hidden; position:relative;
        }
        #vcanvas {
            max-width:100%; max-height:100%; width:auto; height:auto;
            display:block; border-radius:10px;
            border:1px solid #263148; box-shadow:0 12px 36px rgba(0,0,0,0.65);
        }

        .sidebar {
            background:#10111e; border-left:1px solid #252845;
            overflow-y:auto; display:flex; flex-direction:column;
        }
        .section { padding:11px 14px; border-bottom:1px solid #1d2038; }
        .section h2 {
            font-size:11px; font-weight:700; text-transform:uppercase;
            letter-spacing:0.8px; color:#94a3b8; margin-bottom:7px;
            display:flex; align-items:center; gap:6px;
        }
        .badge { font-size:9px; padding:2px 6px; border-radius:8px; font-weight:700; }
        .b-green  { background:rgba(34,197,94,0.18); color:#4ade80; border:1px solid rgba(34,197,94,0.35); }
        .b-purple { background:linear-gradient(90deg,#7c3aed,#db2777); color:#fff; }
        .b-blue   { background:linear-gradient(90deg,#0284c7,#2563eb); color:#fff; }
        .b-red    { background:rgba(239,68,68,0.22); color:#fca5a5; border:1px solid rgba(239,68,68,0.45); }
        .b-amber  { background:rgba(245,158,11,0.22); color:#fde047; border:1px solid rgba(245,158,11,0.45); }
        .time-hint { font-size:10px; color:#64748b; margin-left:auto; }

        .row { display:flex; gap:8px; align-items:center; }
        input[type=range] { flex:1; accent-color:#38bdf8; }
        .conf-val { font-size:12px; font-weight:700; color:#38bdf8; min-width:32px; }

        .input-row { display:flex; gap:6px; margin-top:7px; }
        .input-row input {
            flex:1; background:#191b30; border:1px solid #2d3154; color:#fff;
            padding:6px 9px; border-radius:6px; font-size:12px; outline:none;
        }
        .input-row input:focus { border-color:#38bdf8; }
        button {
            background:#2563eb; color:#fff; border:none; border-radius:6px;
            padding:5px 10px; font-size:11px; font-weight:600; cursor:pointer;
        }
        button:hover { background:#1d4ed8; }
        button.sec { background:#1e293b; border:1px solid #334155; }
        button.sec:hover { background:#334155; }
        button.armed { background:#dc2626; border-color:#f87171; }
        button.fix-btn {
            background:rgba(245,158,11,0.16); color:#fbbf24;
            border:1px solid rgba(245,158,11,0.35); padding:2px 6px; font-size:10px;
        }

        .det-list { list-style:none; }
        .det-item {
            display:flex; flex-direction:column; gap:3px;
            padding:6px 8px; margin-bottom:5px;
            background:#17192d; border-radius:6px; border-left:3px solid;
        }
        .det-top { display:flex; align-items:center; gap:6px; }
        .det-label { flex:1; font-size:13px; font-weight:600; }
        .det-meta { font-size:11px; color:#94a3b8; display:flex; justify-content:space-between; }
        .det-conf { font-size:11px; font-weight:700; padding:1px 6px; border-radius:10px; }
        .c-high { background:rgba(34,197,94,0.15); color:#4ade80; }
        .c-med  { background:rgba(250,204,21,0.15); color:#facc15; }
        .c-low  { background:rgba(248,113,113,0.15); color:#f87171; }

        .brain-box {
            background:#17192c; border-radius:7px; padding:8px 10px;
            font-size:12px; line-height:1.45; color:#cbd5e1; border:1px solid #282c4d;
        }
        .answer-box {
            margin-top:6px; background:#0f172a; border-radius:6px; padding:7px 9px;
            font-size:12px; line-height:1.45; color:#bae6fd; border:1px solid #1e3a8a;
            display:none;
        }
        .mem-item {
            display:flex; justify-content:space-between; align-items:center;
            padding:5px 8px; margin-bottom:3px;
            background:#17192c; border-radius:5px; font-size:11.5px; gap:8px;
        }
        .mem-name { font-weight:600; color:#7dd3fc; }
        .mem-where { color:#94a3b8; font-size:10.5px; text-align:right; }
        .ev-item { font-size:10.5px; color:#94a3b8; padding:2px 0; border-bottom:1px solid #191c33; }
        .status-msg { font-size:11px; color:#4ade80; margin-top:4px; min-height:14px; }
        .empty { color:#475569; font-size:12px; text-align:center; padding:8px; }

        @media (max-width:950px) {
            .main { grid-template-columns:1fr; grid-template-rows:52vh 1fr; }
            .sidebar { border-left:none; border-top:1px solid #252845; }
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="title-wrap">
            <h1>🤖 Robot Vision Console</h1>
            <div class="view-tabs">
                <button class="tab-btn active" id="tab-rgb" onclick="setView('rgb')">RGB + Boxes</button>
                <button class="tab-btn" id="tab-depth" onclick="setView('depth')">Depth Map</button>
                <button class="tab-btn" id="tab-split" onclick="setView('split')">Split (RGB | Depth)</button>
                <button class="tab-btn active" id="btn-skel" onclick="toggleOpt('skeleton')">🦴 Skeleton</button>
                <button class="tab-btn active" id="btn-flow" onclick="toggleOpt('flow')">🌊 Flow</button>
            </div>
        </div>
        <div class="stats">
            <div class="stat"><div class="dot" id="live-dot"></div><span id="fps-d">-- FPS</span></div>
            <div class="stat"><span id="ms-d">YOLO --ms | Depth --ms</span></div>
            <div class="stat"><span class="badge b-blue" id="cam-badge">CAM STEADY</span></div>
            <div class="stat">
                <button class="sec" id="audio-btn" onclick="toggleAudio()">🔇 Sound Alert</button>
            </div>
        </div>
    </div>

    <div class="safety-bar safety-SAFE" id="safety-bar">
        <span id="safety-text">PATH CLEAR — Initializing…</span>
        <span class="steer-pill" id="steer-pill">FORWARD OK</span>
    </div>

    <div class="main">
        <div class="video-panel">
            <canvas id="vcanvas"></canvas>
            <div id="stream-status" style="position:absolute;bottom:20px;right:22px;background:rgba(15,23,42,0.85);color:#94a3b8;padding:4px 10px;border-radius:999px;font-size:11px;border:1px solid #334155;">Connecting camera…</div>
        </div>

        <div class="sidebar">
            <!-- Live Controls & Fusion Tuning -->
            <div class="section">
                <h2>
                    ⚙️ Detection & Tuning
                    <button class="sec" id="lock-btn" style="margin-left:auto;padding:2px 7px;font-size:10px;" onclick="toggleLock()">🔒 Vocab Locked</button>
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
                <div class="status-msg" id="tune-msg"></div>
            </div>

            <!-- Teach & Fine-Tune Custom YOLO -->
            <div class="section">
                <h2>
                    🎓 Teach & Fine-Tune YOLO
                    <span class="badge b-green" id="custom-badge" style="display:none;">CUSTOM ACTIVE</span>
                    <span class="time-hint" id="train-count">0 samples</span>
                </h2>
                <div class="input-row" style="margin-top:0;">
                    <input type="text" id="train-label" placeholder="Hold item & type name (e.g. my_glasses)…">
                    <button onclick="captureSample(1)">📸 1x</button>
                    <button onclick="captureSample(10)" style="background:#7c3aed;">🎥 10x</button>
                    <button onclick="startTraining()" style="background:#059669;">🚀 Train</button>
                </div>
                <div class="status-msg" id="train-msg" style="color:#cbd5e1;"></div>
            </div>

            <!-- Live Tracked Objects + Depth + Motion + Danger -->
            <div class="section">
                <h2>🎯 Live Objects, Depth & Motion <span class="time-hint" id="obj-count">0 live</span></h2>
                <ul class="det-list" id="yolo-list">
                    <li class="empty">Scanning…</li>
                </ul>
            </div>

            <!-- Spatial Memory + Ask Robot -->
            <div class="section">
                <h2>
                    💾 Spatial Memory
                    <span class="badge b-blue">WHERE IT WAS</span>
                    <span class="time-hint" id="mem-count"></span>
                </h2>
                <div class="input-row" style="margin-top:0;margin-bottom:7px;">
                    <input type="text" id="ask-input" placeholder="Ask memory (e.g. Where were my spectacles?)">
                    <button onclick="askMemory()">Ask</button>
                </div>
                <div class="answer-box" id="ask-answer"></div>
                <div id="mem-list"></div>
                <div style="margin-top:6px;" id="event-list"></div>
            </div>

            <!-- Ollama Thinking Brain -->
            <div class="section" style="flex:1;">
                <h2>
                    🧠 Ollama Brain
                    <span class="badge b-purple" id="brain-badge">ACTIVE</span>
                    <button class="sec" style="padding:2px 7px;font-size:10px;" onclick="thinkNow()">Think</button>
                    <span class="time-hint" id="vis-time"></span>
                </h2>
                <div style="font-size:10px;color:#64748b;margin-bottom:5px;" id="cloud-note"></div>
                <div class="brain-box" id="brain-conclusion">Starting…</div>
            </div>
        </div>
    </div>

    <script>
        let audioArmed = false;
        let lastBeepTime = 0;
        let audioCtx = null;

        function toggleAudio() {
            audioArmed = !audioArmed;
            const btn = document.getElementById('audio-btn');
            btn.textContent = audioArmed ? '🔊 Alert Armed' : '🔇 Sound Alert';
            btn.className = audioArmed ? 'armed' : 'sec';
            if (audioArmed && !audioCtx) {
                audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            }
        }

        function playDangerBeep() {
            const now = Date.now();
            if (!audioArmed || !audioCtx || now - lastBeepTime < 1200) return;
            lastBeepTime = now;
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = 'sawtooth';
            osc.frequency.setValueAtTime(760, audioCtx.currentTime);
            gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.18);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.19);
        }

        async function setView(mode) {
            await fetch('/api/view/' + mode);
            ['rgb', 'depth', 'split'].forEach(m => {
                document.getElementById('tab-' + m).className = 'tab-btn' + (m === mode ? ' active' : '');
            });
        }

        async function toggleOpt(opt) {
            const r = await fetch('/api/toggle/' + opt, {method: 'POST'});
            const res = await r.json();
            document.getElementById('btn-skel').className = 'tab-btn' + (res.show_skeleton ? ' active' : '');
            document.getElementById('btn-flow').className = 'tab-btn' + (res.show_flow ? ' active' : '');
        }

        async function addClass() {
            const inp = document.getElementById('new-class');
            const name = inp.value.trim();
            if (!name) return;
            document.getElementById('tune-msg').textContent = 'Tuning YOLO-World for "' + name + '"…';
            const r = await fetch('/api/add_class', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({name})
            });
            const res = await r.json();
            document.getElementById('tune-msg').textContent = res.msg;
            inp.value = '';
            poll();
        }

        async function fixMistake(wrongLabel) {
            const correct = prompt('YOLO called this "' + wrongLabel + '". What is it really? (e.g. spectacles, bottle, pen)');
            if (!correct || !correct.trim()) return;
            const r = await fetch('/api/correct', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({wrong: wrongLabel, correct: correct.trim()})
            });
            const res = await r.json();
            document.getElementById('tune-msg').textContent = res.msg;
            poll();
        }

        async function askMemory() {
            const inp = document.getElementById('ask-input');
            const q = inp.value.trim();
            if (!q) return;
            const box = document.getElementById('ask-answer');
            box.style.display = 'block';
            box.textContent = 'Thinking from spatial memory…';
            const r = await fetch('/api/ask', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({question: q})
            });
            const res = await r.json();
            box.textContent = res.answer;
        }

        async function thinkNow() {
            await fetch('/api/think_now', {method:'POST'});
            document.getElementById('brain-badge').textContent = 'THINKING…';
        }

        async function saveSnap() {
            const r = await fetch('/api/snapshot', {method:'POST'});
            const res = await r.json();
            document.getElementById('tune-msg').textContent = res.msg;
        }

        async function toggleLock() {
            const r = await fetch('/api/vocab_lock', {method:'POST'});
            const res = await r.json();
            const lb = document.getElementById('lock-btn');
            lb.textContent = res.vocab_locked ? '🔒 Vocab Locked' : '🔓 Auto-Tune Open';
        }

        async function captureSample(count) {
            const label = document.getElementById('train-label').value.trim();
            if (!label) {
                document.getElementById('train-msg').textContent = 'Type an object name first.';
                return;
            }
            const msg = document.getElementById('train-msg');
            for (let i = 0; i < count; i++) {
                msg.textContent = count > 1 ? 'Capturing sample ' + (i+1) + '/' + count + ' (rotate object)…' : 'Capturing sample…';
                const r = await fetch('/api/train/capture', {
                    method:'POST', headers:{'Content-Type':'application/json'},
                    body: JSON.stringify({label})
                });
                const res = await r.json();
                msg.textContent = res.msg;
                if (count > 1 && i < count - 1) await new Promise(res => setTimeout(res, 240));
            }
            poll();
        }

        async function startTraining() {
            const msg = document.getElementById('train-msg');
            msg.textContent = 'Starting custom YOLO11 fine-tuning on MPS…';
            const r = await fetch('/api/train/start', {method:'POST'});
            const res = await r.json();
            msg.textContent = res.msg;
            poll();
        }

        let seenServerId = null;

        // Resilient frame-by-frame canvas renderer (never freezes black on tab sleep or server restart)
        (function startVideoLoop() {
            const canvas = document.getElementById('vcanvas');
            const ctx = canvas.getContext('2d');
            const badge = document.getElementById('stream-status');

            async function tick() {
                const t0 = performance.now();
                try {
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
                    const elapsed = performance.now() - t0;
                    const wait = Math.max(8, 33 - elapsed);
                    setTimeout(tick, wait);
                } catch (e) {
                    badge.style.display = 'block';
                    badge.textContent = 'Reconnecting camera…';
                    setTimeout(tick, 300);
                }
            }
            tick();
        })();

        async function poll() {
            try {
                const [dR, bR, mR, tR] = await Promise.all([
                    fetch('/api/detections', {cache: 'no-store'}),
                    fetch('/api/brain', {cache: 'no-store'}),
                    fetch('/api/memory', {cache: 'no-store'}),
                    fetch('/api/train/status', {cache: 'no-store'}),
                ]);
                const d = await dR.json();
                const b = await bR.json();
                const m = await mR.json();
                const t = await tR.json();

                if (d.server_id) {
                    if (seenServerId && seenServerId !== d.server_id) {
                        window.location.reload();
                        return;
                    }
                    seenServerId = d.server_id;
                }

                document.getElementById('fps-d').textContent = d.fps.toFixed(1) + ' FPS';
                document.getElementById('ms-d').textContent =
                    'YOLO ' + d.yolo_ms.toFixed(0) + 'ms | Depth ' + d.depth_ms.toFixed(0) + 'ms';
                document.getElementById('obj-count').textContent = d.detections.length + ' live';
                if (d.view_mode) {
                    ['rgb', 'depth', 'split'].forEach(m => {
                        const tb = document.getElementById('tab-' + m);
                        if (tb) tb.className = 'tab-btn' + (m === d.view_mode ? ' active' : '');
                    });
                }
                document.getElementById('btn-skel').className = 'tab-btn' + (d.show_skeleton ? ' active' : '');
                document.getElementById('btn-flow').className = 'tab-btn' + (d.show_flow ? ' active' : '');
                const cb = document.getElementById('cam-badge');
                if (d.flow && d.flow.camera_moving) {
                    cb.textContent = 'CAM MOVING (' + d.flow.points + ' pts)';
                    cb.className = 'badge b-amber';
                } else {
                    cb.textContent = 'CAM STEADY (' + (d.flow ? d.flow.points : 0) + ' pts)';
                    cb.className = 'badge b-green';
                }

                // Safety bar
                const saf = d.safety || {level:'SAFE', headline:'PATH CLEAR', steering:'FORWARD OK'};
                const bar = document.getElementById('safety-bar');
                bar.className = 'safety-bar safety-' + saf.level;
                document.getElementById('safety-text').textContent =
                    (saf.level === 'DANGER' ? '🚨 ' : saf.level === 'CAUTION' ? '⚠️ ' : '✅ ') + saf.headline;
                document.getElementById('steer-pill').textContent = saf.steering;
                if (saf.level === 'DANGER') playDangerBeep();

                // Live objects
                const yl = document.getElementById('yolo-list');
                if (!d.detections.length) {
                    yl.innerHTML = '<li class="empty">No objects above ' + Math.round(d.threshold * 100) + '%</li>';
                } else {
                    yl.innerHTML = d.detections.map(x => {
                        const p = Math.round(x.confidence * 100);
                        const c = p >= 65 ? 'c-high' : p >= 40 ? 'c-med' : 'c-low';
                        const safe = x.label.replace(/'/g, "\\'");
                        const tBadge = x.threat === 'DANGER'
                            ? '<span class="badge b-red">DANGER</span>'
                            : (x.threat === 'CAUTION' ? '<span class="badge b-amber">CAUTION</span>' : '');
                        const rBadge = x.reid ? '<span class="badge b-blue">Re-ID</span>' : '';
                        const extraHuman = (x.expression || x.pose_action)
                            ? '<div style="font-size:10.5px;color:#67e8f9;">🎭 ' +
                              [x.expression, x.pose_action].filter(Boolean).join(' · ') + '</div>'
                            : '';
                        return '<li class="det-item" style="border-color:' + x.color + '">' +
                            '<div class="det-top">' +
                            '<span class="det-label">' + x.label + ' <span style="color:#64748b;font-size:11px;">#' + x.track_id + '</span></span>' +
                            rBadge + tBadge +
                            '<span class="det-conf ' + c + '">' + p + '%</span>' +
                            '<button class="fix-btn" onclick="fixMistake(\'' + safe + '\')">Fix</button>' +
                            '</div>' +
                            '<div class="det-meta">' +
                            '<span>📏 ' + x.est_dist + ' (' + Math.round(x.closeness) + '% close)</span>' +
                            '<span>🧭 ' + x.screen_zone + ' · ' + x.motion + '</span>' +
                            '</div>' + extraHuman + '</li>';
                    }).join('');
                }

                // Memory
                document.getElementById('mem-count').textContent = m.total_known + ' remembered';
                const ml = document.getElementById('mem-list');
                if (m.objects.length) {
                    ml.innerHTML = m.objects.slice(0, 7).map(o => {
                        const when = o.age_s <= 2 ? 'LIVE' : o.age_s + 's ago';
                        return '<div class="mem-item">' +
                            '<span class="mem-name">' + o.name + '</span>' +
                            '<span class="mem-where">' + o.last_zone + ' · ' + o.last_est_dist + ' · ' + when + '</span>' +
                            '</div>';
                    }).join('');
                } else {
                    ml.innerHTML = '<div class="empty">Building spatial memory…</div>';
                }

                const el = document.getElementById('event-list');
                el.innerHTML = (m.events || []).slice(0, 4).map(ev =>
                    '<div class="ev-item">[' + ev.time + '] ' + ev.message + '</div>'
                ).join('');

                // Brain + Lock + Training status
                const lb = document.getElementById('lock-btn');
                if (lb) lb.textContent = m.vocab_locked ? '🔒 Vocab Locked' : '🔓 Auto-Tune Open';
                if (t) {
                    document.getElementById('train-count').textContent = (t.total_samples || 0) + ' samples';
                    document.getElementById('custom-badge').style.display = t.has_custom_model ? 'inline-block' : 'none';
                    if (t.state === 'training' || t.state === 'ready' || t.state === 'error') {
                        document.getElementById('train-msg').textContent = t.message;
                    }
                }
                const dot = document.getElementById('live-dot');
                dot.className = 'dot' + (b.status === 'analyzing' ? ' analyzing' : '');
                document.getElementById('brain-badge').textContent = b.status === 'analyzing' ? 'THINKING…' : 'ACTIVE';
                document.getElementById('vis-time').textContent = b.timestamp ? b.timestamp + ' (' + b.duration_s + 's)' : '';
                document.getElementById('cloud-note').textContent = b.backend + (b.cloud_note ? ' • ' + b.cloud_note : '');
                document.getElementById('brain-conclusion').textContent = b.conclusion || b.vision_text;

            } catch (e) {}
        }

        document.getElementById('cslider').addEventListener('input', async function() {
            document.getElementById('cval').textContent = this.value + '%';
            await fetch('/api/confidence/' + this.value);
        });
        document.getElementById('new-class').addEventListener('keydown', e => { if (e.key === 'Enter') addClass(); });
        document.getElementById('ask-input').addEventListener('keydown', e => { if (e.key === 'Enter') askMemory(); });

        setInterval(poll, 350);
        poll();
    </script>
</body>
</html>
"""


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
        cv2.putText(left, "RGB + DETECTIONS", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, "DEPTH ANYTHING V2", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        out = np.hstack([left, right])
    else:
        out = rgb_frame

    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return jpg.tobytes()


def generate_frames():
    while True:
        jpg_bytes = get_current_jpeg()
        if jpg_bytes is None:
            time.sleep(0.03)
            continue
        header = (
            f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg_bytes)}\r\n\r\n"
        ).encode("ascii")
        yield header + jpg_bytes + b"\r\n"
        time.sleep(0.033)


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
        "inference_ms": yolo_ms_val,
        "yolo_ms": yolo_ms_val,
        "depth_ms": depth_ms_val,
        "pose_ms": pose_ms_val,
        "threshold": conf_threshold,
        "view_mode": view_mode,
        "show_skeleton": show_skeleton,
        "show_flow": show_flow,
    })


@app.route("/api/toggle/<opt>", methods=["POST"])
def toggle_opt(opt):
    global show_skeleton, show_flow
    if opt == "skeleton":
        show_skeleton = not show_skeleton
    elif opt == "flow":
        show_flow = not show_flow
    return jsonify({"show_skeleton": show_skeleton, "show_flow": show_flow})


@app.route("/api/brain")
def api_brain():
    return jsonify(brain.get_state())


@app.route("/api/memory")
def api_memory():
    return jsonify(memory.snapshot_for_ui())


@app.route("/api/view/<mode>")
def set_view(mode):
    global view_mode
    if mode in ("rgb", "depth", "split"):
        view_mode = mode
    return jsonify({"view_mode": view_mode})


@app.route("/api/confidence/<int:val>")
def set_confidence(val):
    global conf_threshold
    conf_threshold = max(0.05, min(0.95, val / 100.0))
    return jsonify({"threshold": conf_threshold})


@app.route("/api/add_class", methods=["POST"])
def api_add_class():
    data = flask_request.json or {}
    name = str(data.get("name", "")).strip().lower()
    if not name:
        return jsonify({"status": "error", "msg": "Enter an object name."})
    added, updated = memory.add_class(name)
    if added:
        queue_classes_update(updated)
        return jsonify({"status": "ok", "msg": f"Added '{name}' — YOLO-World tuned!"})
    return jsonify({"status": "ok", "msg": f"'{name}' is already in YOLO-World classes."})


@app.route("/api/correct", methods=["POST"])
def api_correct():
    data = flask_request.json or {}
    wrong = str(data.get("wrong", "")).strip().lower()
    correct = str(data.get("correct", "")).strip().lower()
    if not wrong or not correct:
        return jsonify({"status": "error", "msg": "Provide wrong and correct labels."})
    updated = memory.add_correction(wrong, correct)
    queue_classes_update(updated)
    brain.trigger_now()
    return jsonify({"status": "learned", "msg": f"Learned: '{wrong}' → '{correct}' & tuned YOLO!"})


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = flask_request.json or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify({"answer": "Ask a question like: Where were my spectacles?"})
    answer = brain.ask_memory(question)
    return jsonify({"answer": answer})


@app.route("/api/think_now", methods=["POST"])
def api_think_now():
    brain.trigger_now()
    return jsonify({"status": "triggered"})


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    with state_lock:
        frame = latest_rgb_frame.copy() if latest_rgb_frame is not None else None
    if frame is None:
        return jsonify({"status": "error", "msg": "No frame available yet."})
    fname = f"robot_snap_{time.strftime('%H%M%S')}.jpg"
    cv2.imwrite(os.path.join(BASE_DIR, fname), frame)
    return jsonify({"status": "ok", "msg": f"Saved {fname}"})


@app.route("/api/vocab_lock", methods=["POST"])
def api_vocab_lock():
    locked = memory.set_vocab_locked(not memory.is_vocab_locked())
    return jsonify({"vocab_locked": locked})


@app.route("/api/train/capture", methods=["POST"])
def api_train_capture():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized yet."})
    data = flask_request.json or {}
    label = str(data.get("label", "")).strip().lower()
    with state_lock:
        frame = latest_raw_frame.copy() if latest_raw_frame is not None else None
        dmap = latest_depth_map.copy() if latest_depth_map is not None else None
        dets = list(latest_tracked)
    if frame is None:
        return jsonify({"ok": False, "msg": "No live camera frame yet."})
    res = fine_tuner.capture_sample(frame, label, depth_map=dmap, detections=dets)
    if res.get("ok"):
        added, updated = memory.add_class(label)
        if added:
            queue_classes_update(updated)
    return jsonify(res)


@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    if fine_tuner is None:
        return jsonify({"ok": False, "msg": "Trainer not initialized yet."})
    return jsonify(fine_tuner.start_training(epochs=25))


@app.route("/api/train/status")
def api_train_status():
    if fine_tuner is None:
        return jsonify({"state": "idle", "total_samples": 0, "has_custom_model": False})
    return jsonify(fine_tuner.get_state())


# ─── Main Loop (Triple-Fusion YOLO + Depth + Pose + Flow + ReID) ─────────────
def main():
    global fusion_detector, fine_tuner
    global latest_raw_frame, latest_rgb_frame, latest_depth_vis, latest_depth_map
    global latest_tracked, latest_safety, latest_flow_info
    global fps_value, yolo_ms_val, depth_ms_val, pose_ms_val, running

    print("=" * 68)
    print("  🤖 ROBOT VISION PRO — YOLO11m + YOLOv8l-Worldv2 + Custom + VLM")
    print("=" * 68)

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

    print("[Camera] Opening...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("ERROR: Cannot open camera! Check System Settings > Privacy > Camera.")
        sys.exit(1)
    print("[Camera] Open!")

    tracker = ObjectTracker(max_missed_frames=12)
    brain.start(provide_brain_inputs)

    from werkzeug.serving import make_server

    def start_http(host_addr):
        try:
            srv = make_server(host_addr, 5050, app, threaded=True)
            srv.serve_forever()
        except Exception as e:
            print(f"[HTTP] {host_addr}:5050 notice: {e}")

    threading.Thread(target=start_http, args=("0.0.0.0",), daemon=True).start()
    threading.Thread(target=start_http, args=("::1",), daemon=True).start()

    print("\n  🌐 Open in browser: http://localhost:5050/?live=1\n")

    frame_idx = 0
    fps_count = 0
    fps_timer = time.time()
    cached_depth_map: np.ndarray | None = None
    cached_depth_vis: np.ndarray | None = None
    cached_pose_data: dict = {"poses": [], "faces": []}

    try:
        while running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            frame_idx += 1

            # 1. Depth Anything V2 every Nth frame on MPS
            if cached_depth_map is None or (frame_idx % DEPTH_EVERY_N_FRAMES == 0):
                td0 = time.time()
                cached_depth_map = depth_est.estimate(frame)
                if view_mode != "rgb" or cached_depth_vis is None:
                    cached_depth_vis = depth_est.colorize(cached_depth_map, w, h)
                depth_ms_val = (time.time() - td0) * 1000.0

            # 2. Stagger Pose (odd frames) & Facial Expressions (even frames)
            tp0 = time.time()
            pf = pose_expr.analyze(
                frame,
                run_pose=(frame_idx == 1 or frame_idx % 2 == 1),
                run_face=(frame_idx == 1 or frame_idx % 2 == 0),
            )
            if frame_idx == 1 or frame_idx % 2 == 1:
                cached_pose_data["poses"] = pf["poses"]
            if frame_idx == 1 or frame_idx % 2 == 0:
                cached_pose_data["faces"] = pf["faces"]
            pose_ms_val = (time.time() - tp0) * 1000.0

            # 3. Fused Detection (YOLO11m + YOLOv8l-Worldv2 + Custom YOLO + Visual Re-ID recovery)
            ty0 = time.time()
            raw_dets = fusion_detector.detect(
                frame, conf_threshold=conf_threshold, memory=memory, reid_gallery=reid_gallery
            )
            yolo_ms_val = (time.time() - ty0) * 1000.0

            # 4. Cross-validate humans vs pose skeletons (stops cap->person mistakes) & attach expressions
            raw_dets = pose_expr.refine_detections(raw_dets, cached_pose_data)

            # 5. Sample Depth Anything V2 closeness for every surviving detection
            for d in raw_dets:
                d.update(depth_est.sample_box_depth(cached_depth_map, d["box"], w, h))

            # 6. Optical Flow tracking across visual points
            flow_info = flow_tracker.update(frame, active_boxes=[d["box"] for d in raw_dets])

            # 7. Multi-object tracking, flow bridging, Re-ID continuity, motion & collision danger
            tracked, safety, departed = tracker.update(
                raw_dets, w, h, bgr_frame=frame, flow_tracker=flow_tracker, reid_gallery=reid_gallery
            )
            memory.record_tracked_frame(tracked, safety, departed)

            # 8. Render clean overlays
            annotated = frame.copy()
            pulse_on = (frame_idx % 8) < 5
            flow_tracker.draw_overlay(annotated, show_points=show_flow)
            draw_pose_and_face_overlay(annotated, cached_pose_data, show_skeleton=show_skeleton)
            draw_tracked_overlay(annotated, tracked, safety, pulse_on=pulse_on)

            depth_view = None
            if view_mode != "rgb":
                if cached_depth_vis is None:
                    cached_depth_vis = depth_est.colorize(cached_depth_map, w, h)
                depth_view = cached_depth_vis.copy()
                draw_pose_and_face_overlay(depth_view, cached_pose_data, show_skeleton=show_skeleton)
                draw_tracked_overlay(depth_view, tracked, safety, pulse_on=pulse_on)

            fps_count += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 0.5:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_timer = time.time()

            hud = f"FPS:{fps_value:.1f} | Fusion:{yolo_ms_val:.0f}ms | Pose:{pose_ms_val:.0f}ms | Depth:{depth_ms_val:.0f}ms | Obj:{len(tracked)}"
            (htw, hth), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(annotated, (8, h - hth - 18), (18 + htw, h - 6), (12, 16, 28), -1)
            cv2.putText(annotated, hud, (13, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (74, 222, 128), 1, cv2.LINE_AA)

            with state_lock:
                latest_raw_frame = frame.copy()
                latest_rgb_frame = annotated
                latest_depth_vis = depth_view
                latest_depth_map = cached_depth_map
                latest_tracked = tracked
                latest_safety = safety
                latest_flow_info = flow_info

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        running = False
        brain.stop()
        memory.save()
        cap.release()
        print("Memory saved. Done.")


if __name__ == "__main__":
    main()
