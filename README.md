<div align="center">

![Depth-Robotics Architecture Banner](assets/architecture_banner.png)

# 🤖 Depth-Robotics: Google-Lens Vision & 3D Autonomous Agent

[![Live Interactive Explorer](https://img.shields.io/badge/🌐_Live_Interactive_Explorer-Open_GitHub_Pages-0ea5e9?style=for-the-badge)](https://smit-rathod07.github.io/depth-robotics/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch MPS / CUDA](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO11_+_YOLOE_+_CLIP-5,265+_Classes-4ade80?style=for-the-badge)](https://docs.ultralytics.com/)

**[🌐 Open the Live Interactive Web Explorer & Kalman Simulator](https://smit-rathod07.github.io/depth-robotics/)**  
*(Real-time Kalman+Flow visualizer, benchmarks, architecture, and local deployment guide — runs directly in your browser!)*

</div>

---

## 🎯 Multi-Model RGB Fusion + Calibrated Metric Depth

![RGB + Multi-Model Fusion alongside Depth Anything V2](assets/showcase_rgb_depth.png)

*Live inference combining **YOLO11m (COCO 80)** + **OpenImages V7 (600)** + **YOLOE Prompt-Free (4,585)** + **Depth Anything V2** calibrated metric distances.*

---

## ✨ Core Capabilities

| Layer | Technology | What It Solves |
| :--- | :--- | :--- |
| **1. Multi-Taxonomy Detection** | `YOLO11m` (80) + `YOLOv8s-OIV7` (600) + `YOLOE-11s-PF` (4,585) + `YOLOv8s-Worldv2` + `custom_yolo.pt` | Recognizes 5,265+ living & non-living object structures simultaneously without locking into tiny class lists |
| **2. Zero-Lag 28 FPS Tracking** | **8-State Constant-Velocity Kalman Filter** (`[cx, cy, w, h, vx, vy, vw, vh]`) + **Lucas-Kanade Optical Flow** + `ai_gen_id` gating | Eliminates stale-frame bounding box snapback; tracks smoothly at `26.7–28.3 FPS` (`FLOW 0.9 ms`) |
| **3. Bayesian Belief Filter** | Log-Odds recursive filter $L_t = \text{clip}(0.82 L_{t-1} + 0.65\,\text{logit}(p_t))$ | Suppresses 1-frame hallucinations while stabilizing confident detections |
| **4. 3D Anti-Spoof Liveness** | Least-squares depth plane fit $Z = ax + by + c$ ($R^2 \ge 0.90$) + FG-BG depth jump $\Delta Z$ + YOLO-Pose + MediaPipe Face | Rejects **tilted flat photos/screens** (`FLAT_PHOTO`), **hung shirts** (`HUNG_CLOTHING`), and **reflections**, while verifying **sitting humans** (`LIVE_PERSON`) |
| **5. Google Lens + Web Learner** | OpenAI **CLIP ViT-B/32** (`512D` vector memory) + Local **`qwen3-vl:4b`** OCR + **Wikipedia & Wikimedia Commons APIs** | Click any object for deep OCR/brand/encyclopedia lookup; crawl web photos + embed vectors for instant 1-shot recognition |
| **6. Human-in-the-Loop Correction** | Interactive Annotation Canvas + `train.py` (`freeze=10`, cosine LR) + Leakage-free **70/20/10 session split** | Never auto-trains on raw errors; logs `{image, mistake, correction}` to `correction_log.csv` & evaluates unseen `test/` |
| **7. ORB Feature Matching** | **CLAHE** illumination normalization + multi-scale ORB + `0.72` Lowe ratio + **`USAC_MAGSAC`** homography | Improves structural texture Re-ID & camera/object matching under varying light |
| **8. Robotics & Navigation** | 2D Metric **SLAM** Occupancy Grid (`A*` pathing + Return Home) + **Q-Learning Simulator** + **ESP32 Serial/WiFi Bridge** | Translates visual depth & landmarks into autonomous steering signals |

---

## 📊 Empirical Benchmarks & Verification

![Unseen Test Generalization and Latency Comparison](assets/benchmark_comparison.png)

* **Unseen Test Set (`n=33`, strictly held-out from training):**
  * **Naive unfrozen small fine-tune (`yolo11n`):** `0.227` mAP50, `24.4%` Precision, `339` False Positives (catastrophic forgetting).
  * **Frozen-backbone transfer learning (`yolo11m, freeze=10`):** **`0.593` mAP50**, **`77.3%` Precision**, **`16` False Positives** (beating untouched COCO baseline Precision `72.6%`).
* **Tilted 2D Spoof vs. 3D Live Human Test:**
  * Tilted flat screen/photo (even with detected Face + Pose): **`R² = 1.00`, residual `σZ = 0.000`** $\rightarrow$ Rejected as `FLAT_PHOTO`.
  * Real sitting human: **`ΔZ = -2.06`, relief `0.42`, `R² = 0.02`** $\rightarrow$ Confirmed `LIVE_PERSON`.

---

## 🧮 Mathematical Pipeline Overview

1. **Confidence-Adaptive 8D Kalman Filter (`kalman_bayesian.py`):**
   Between async AI ticks, bounding boxes propagate via $\mathbf{x}_{t|t-1} = \mathbf{F}\mathbf{x}_{t-1|t-1}$ fused with median Lucas-Kanade optical flow deltas inside each box. Measurement noise $\mathbf{R}(c)$ scales inversely with detector confidence so uncertain frames are smoothed rather than jittering.
2. **Tilted-Plane 3D Liveness (`liveness_filter.py`):**
   A flat photo held at an angle has high raw depth variance ($\text{std}(Z) > 0$), defeating naive variance checks. Fitting an ordinary least-squares plane $\hat{Z} = ax + by + c$ across normalized box coordinates measures true **non-planar 3D relief** ($\sigma_{\text{res}}$) and **planarity** ($R^2 \ge 0.90$).

---

## 📁 Clean Project Architecture

```text
depth-robotics/
├── app.py                     # Multi-threaded Flask console + 7-tab Web UI (localhost:5050)
├── detector_fusion.py         # 5-way detector fusion (YOLO11m + OIV7-600 + YOLOE-4585 + World + Custom)
├── google_lens_engine.py      # CLIP ViT-B/32 512D vector DB + Qwen3-VL OCR + Wikipedia/Wikimedia crawler
├── kalman_bayesian.py         # 8-state Kalman filter + Joseph covariance + Log-Odds Bayesian belief
├── tracker_danger.py          # Multi-object tracking, IoU+Mahalanobis matching, radial collision engine
├── liveness_filter.py         # 3D plane-fit anti-spoof, FG-BG step, glare & anatomy checks
├── flow_reid.py               # Lucas-Kanade optical flow + CLAHE-ORB & HSV Re-ID gallery
├── vision_depth.py            # Depth Anything V2 calibrated metric depth estimator
├── pose_expressions.py        # YOLO11-Pose skeleton + MediaPipe FaceLandmarker (52 blendshapes)
├── memory_brain.py            # Persistent spatial memory & background Ollama reasoning loop
├── custom_trainer.py          # Human-in-the-loop staging, 70/20/10 splitter, correction audit log
├── train.py                   # Transfer-learning CLI + unseen test/ evaluation & baseline comparison
├── bootstrap_dataset.py       # Leakage-free COCO train2017 / val2017 balanced bootstrapper
├── orb_match.py               # Standalone CLAHE + multi-scale ORB + USAC_MAGSAC feature matcher
├── spatial_slam_map.py        # 2D occupancy grid SLAM + A* Return-Home path planner
├── robot_brain_rl.py          # Background tabular Q-learning robot & ESP32 hardware bridge
├── esp32_robot_firmware.ino   # Physical microcontroller differential-drive firmware
├── docs/index.html            # Live interactive GitHub Pages showcase & Kalman simulator
└── assets/                    # Architecture, benchmark, and inference visuals
```

*(Private datasets, model weights `*.pt`, `lens_memory/`, and local logs are excluded via `.gitignore`.)*

---

## 🚀 Quick Start (Run Locally with Webcam + GPU/MPS)

```bash
git clone https://github.com/smit-rathod07/depth-robotics.git
cd depth-robotics
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Optional: pull local multimodal VLM for Google Lens OCR & deep inspection
ollama pull qwen3-vl:4b

# Launch full console at http://localhost:5050
python3 app.py
```

### Standalone Fine-Tuning & Unseen Test Benchmark CLI

```bash
python3 bootstrap_dataset.py
python3 train.py --epochs 20 --base yolo11m.pt --imgsz 384 --eval-baseline
```
