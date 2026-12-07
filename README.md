<div align="center">

![Universal Computer Vision Architecture Banner](assets/cv_architecture_v2.png)

# 👁️ Universal Computer Vision & Google-Lens Engine

[![Live In-Browser Vision Demo](https://img.shields.io/badge/🌐_Live_Vision_Demo-Try_In_Browser-0ea5e9?style=for-the-badge)](https://smit-rathod07.github.io/depth-robotics/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch MPS / CUDA](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO + CLIP](https://img.shields.io/badge/5,265+_Classes-YOLO11_+_YOLOE_+_CLIP-4ade80?style=for-the-badge)](https://docs.ultralytics.com/)

### 👉 **[Launch Live Console: `UNIVERSAL COMPUTER VISION & GOOGLE LENS` (`smit-rathod07.github.io/depth-robotics`)](https://smit-rathod07.github.io/depth-robotics/)** 👈
*(Opens the live 4-tab Computer Vision & Google Lens Web Console directly in your browser — run webcam/photo neural detection, Kalman 30Hz smoothing, live Wikipedia/Wikimedia Lens lookups, and manual annotation exports!)*

</div>

---

## 🎯 Multi-Model RGB Fusion + Calibrated Metric Depth

![RGB + Multi-Model Fusion alongside Depth Anything V2](assets/showcase_rgb_depth.png)

*Live inference combining **YOLO11m (COCO 80)** + **OpenImages V7 (600)** + **YOLOE Prompt-Free (4,585)** + **Depth Anything V2** calibrated metric distances.*

---

## ✨ Core Computer Vision Architecture

| Layer | Technology | What It Solves |
| :--- | :--- | :--- |
| **1. Multi-Taxonomy Detection** | `YOLO11m` (80) + `YOLOv8s-OIV7` (600) + `YOLOE-11s-PF` (4,585) + `YOLOv8s-Worldv2` + `custom_yolo.pt` | Recognizes 5,265+ living & non-living object structures simultaneously without locking into fixed class lists |
| **2. Zero-Lag 28 FPS Tracking** | **8-State Constant-Velocity Kalman Filter** (`[cx, cy, w, h, vx, vy, vw, vh]`) + **Lucas-Kanade Optical Flow** + `ai_gen_id` gating | Eliminates stale-frame bounding box snapback; tracks smoothly at `26.7–28.3 FPS` (`FLOW 0.9 ms`) |
| **3. Bayesian Belief Filter** | Log-Odds recursive filter $L_t = \text{clip}(0.82 L_{t-1} + 0.65\,\text{logit}(p_t))$ | Suppresses 1-frame hallucinations while stabilizing true detections |
| **4. 3D Anti-Spoof Liveness** | Least-squares depth plane fit $Z = ax + by + c$ ($R^2 \ge 0.90$) + FG-BG depth jump $\Delta Z$ + YOLO-Pose + MediaPipe Face | Rejects **tilted flat photos/screens** (`FLAT_PHOTO`), **hung shirts** (`HUNG_CLOTHING`), and **reflections**, while verifying **sitting humans** (`LIVE_PERSON`) |
| **5. Google Lens + Web Learner** | OpenAI **CLIP ViT-B/32** (`512D` vector memory) + Local **`qwen3-vl:4b`** OCR + **Wikipedia & Wikimedia Commons APIs** | Click any object for deep OCR/brand/encyclopedia lookup; crawl web photos + embed vectors for instant 1-shot recognition |
| **6. Human-in-the-Loop Correction** | Interactive Annotation Canvas + `train.py` (`freeze=10`, cosine LR) + Leakage-free **70/20/10 session split** | Never auto-trains on raw errors; logs `{image, mistake, correction}` to `correction_log.csv` & evaluates unseen `test/` |
| **7. ORB Feature Matching** | **CLAHE** illumination normalization + multi-scale ORB + `0.72` Lowe ratio + **`USAC_MAGSAC`** homography | Improves structural texture Re-ID & feature matching under varying lighting |

---

## 📊 Empirical Benchmarks & Verification

![Unseen Test Generalization and Latency Comparison](assets/benchmark_comparison.png)

* **Unseen Open-World Test Set (`n=57` held-out images across 25 internet-learned Living, Non-Living & Engineering classes + Hard Negatives):**
  * **Untouched Pretrained COCO (`yolo11m.pt` on these 25 new classes):** `0.0%` F1 (`0/61` detected).
  * **Trained Open-World Universal Model (`weights/universal_best.pt`, `yolo11m`, `imgsz=512`, 40 epochs on MPS):** **`74.2%` Val mAP50 (`81.7%` Val Precision)** and **`64.7%` Unseen Test mAP50 (`63.0%` Test Recall, `50.8%` mAP50-95)** at `26.1 ms` inference — fused alongside untouched `YOLO11m (80 COCO)` + `OpenImages V7 (600)` + `YOLOE (4,585)` + **`493` CLIP ViT-B/32 Vector Prototypes**.
* **Tilted 2D Spoof vs. 3D Live Human Test:**
  * Tilted flat screen/photo (even with detected Face + Pose): **`R² = 1.00`, residual `σZ = 0.000`** $\rightarrow$ Rejected as `FLAT_PHOTO`.
  * Real sitting human: **`ΔZ = -2.06`, relief `0.42`, `R² = 0.02`** $\rightarrow$ Confirmed `LIVE_PERSON`.

---

## 📁 Pure Computer Vision Codebase

```text
depth-robotics/
├── app.py                     # Multi-threaded Flask console + 4-tab CV UI (Vision Pro, Google Lens, Train & Correct, CV Math)
├── detector_fusion.py         # 5-way detector fusion (YOLO11m + OIV7-600 + YOLOE-4585 + World + Custom)
├── google_lens_engine.py      # CLIP ViT-B/32 512D vector DB + Qwen3-VL OCR + Wikipedia/Wikimedia web learner
├── kalman_bayesian.py         # 8-state Kalman filter + Joseph covariance + Log-Odds Bayesian belief
├── tracker_danger.py          # Multi-object tracking, IoU+Mahalanobis matching, radial motion assessment
├── liveness_filter.py         # 3D plane-fit anti-spoof, FG-BG step, glare & anatomy checks
├── flow_reid.py               # Lucas-Kanade optical flow + CLAHE-ORB & HSV Re-ID gallery
├── vision_depth.py            # Depth Anything V2 calibrated metric depth estimator
├── pose_expressions.py        # YOLO11-Pose skeleton + MediaPipe FaceLandmarker (52 blendshapes)
├── memory_brain.py            # Persistent spatial/semantic memory & background Ollama VLM reasoning
├── custom_trainer.py          # Human-in-the-loop staging, 70/20/10 splitter, correction audit log
├── train.py                   # Transfer-learning CLI + unseen test/ evaluation & baseline comparison
├── bootstrap_dataset.py       # Leakage-free COCO train2017 / val2017 balanced bootstrapper
├── orb_match.py               # Standalone CLAHE + multi-scale ORB + USAC_MAGSAC feature matcher
├── docs/                      # Live GitHub Pages Interactive Vision App (https://smit-rathod07.github.io/depth-robotics/)
└── assets/                    # Architecture, benchmark, and inference visuals
```

---

## 🚀 Quick Start (Run Full PyTorch/MPS Engine Locally)

```bash
git clone https://github.com/smit-rathod07/depth-robotics.git
cd depth-robotics
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Optional: pull local multimodal VLM for Google Lens OCR & deep inspection
ollama pull qwen3-vl:4b

# Launch full CV console at http://localhost:5050
python3 app.py
```

### Standalone Fine-Tuning & Unseen Test Benchmark CLI

```bash
python3 bootstrap_dataset.py
python3 train.py --epochs 20 --base yolo11m.pt --imgsz 384 --eval-baseline
```
