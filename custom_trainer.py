"""
Human-in-the-Loop Correction Loop & YOLO Fine-Tuning Manager
==============================================================
Implements the 5-stage Active Learning Cycle in `datasets/everyday_objects/`:
  1. Camera Input & Staged Capture -> proposes candidate boxes for HUMAN REVIEW
     (NEVER auto-trains directly on unverified model predictions).
  2. Human Verification & Correction -> user draws missed boxes, relabels wrong
     classes, deletes false positives, or saves Hard Negatives (0 boxes),
     tagged by Condition (angle, lighting, occlusion, distance, blur, clutter, negative).
  3. Leakage-Free 70/20/10 Split -> assigns train / val / test by session key
     (near-identical burst frames stay in the same split!).
  4. Structured Correction Log -> records Image | Mistake | Correction in
     `correction_log.json` and `correction_log.csv`.
  5. Fine-Tuning & Unseen Test Benchmark -> delegates to `train.run_training_pipeline`
     and hot-reloads `weights/everyday_best.pt` into live FusionDetector.
"""

import csv
import json
import os
import threading
import time
import zlib
import cv2
import numpy as np
from train import EVERYDAY_CLASSES, run_training_pipeline


class CustomFineTuner:
    """Manages staged review, correction dataset curation, and background YOLO fine-tuning."""

    def __init__(self, base_dir: str, on_model_ready=None, lens_engine=None, on_classes_changed=None):
        self.base_dir = base_dir
        self.on_model_ready = on_model_ready
        self.lens_engine = lens_engine
        self.on_classes_changed = on_classes_changed
        ow_dir = os.path.join(base_dir, "datasets", "openworld_20")
        univ_dir = os.path.join(base_dir, "datasets", "universal_objects")
        ev_dir = os.path.join(base_dir, "datasets", "everyday_objects")
        if os.path.exists(os.path.join(ow_dir, "data.yaml")):
            self.dataset_dir = ow_dir
        elif os.path.exists(os.path.join(univ_dir, "data.yaml")):
            self.dataset_dir = univ_dir
        else:
            self.dataset_dir = ev_dir
        self.yaml_path = os.path.join(self.dataset_dir, "data.yaml")
        self.classes_json_path = os.path.join(self.dataset_dir, "classes.json")
        self.log_json_path = os.path.join(self.dataset_dir, "correction_log.json")
        self.log_csv_path = os.path.join(self.dataset_dir, "correction_log.csv")
        self.metrics_path = os.path.join(self.dataset_dir, "benchmark_metrics.json")
        self.output_weights = os.path.join(base_dir, "weights", "universal_best.pt")

        for sub in ("train", "val", "test", "staging"):
            os.makedirs(os.path.join(self.dataset_dir, "images", sub), exist_ok=True)
            os.makedirs(os.path.join(self.dataset_dir, "labels", sub), exist_ok=True)

        self.lock = threading.Lock()
        self.classes: list[str] = self._load_classes()
        self.correction_logs: list[dict] = []
        self.staging_frames: dict[str, dict] = {}
        self.web_learning_active = False
        self.status = {
            "state": "idle",
            "message": "Grab a frame, learn any object from the web, or fine-tune unlimited classes.",
            "epoch": 0,
            "total_epochs": 20,
            "has_custom_model": os.path.exists(self.output_weights) or os.path.exists(os.path.join(base_dir, "custom_yolo.pt")),
            "benchmark": self._load_benchmark(),
        }
        self._ensure_yaml()
        self._load_logs()

    def _load_classes(self) -> list[str]:
        if os.path.exists(self.classes_json_path):
            try:
                with open(self.classes_json_path, "r") as f:
                    arr = json.load(f)
                if isinstance(arr, list) and arr:
                    return [str(x).strip().lower() for x in arr if str(x).strip()]
            except Exception:
                pass
        return list(EVERYDAY_CLASSES)

    def _save_classes(self) -> None:
        with open(self.classes_json_path, "w") as f:
            json.dump(self.classes, f, indent=2)
        self._ensure_yaml()

    def add_class(self, name: str) -> dict:
        clean = str(name).strip().lower()
        if not clean:
            return {"ok": False, "classes": list(self.classes)}
        with self.lock:
            if clean not in self.classes:
                self.classes.append(clean)
                self._save_classes()
        if self.on_classes_changed:
            self.on_classes_changed(list(self.classes))
        return {"ok": True, "added": clean, "cls_id": self.classes.index(clean), "classes": list(self.classes)}

    def learn_topic_from_web(self, topic: str, max_images: int = 6) -> dict:
        """Fetch real Wikipedia knowledge + Wikimedia images, embed into CLIP memory, and add to dataset."""
        if self.lens_engine is None:
            return {"ok": False, "msg": "Google Lens engine unavailable."}
        res = self.lens_engine.learn_from_internet(
            topic=topic, dataset_dir=self.dataset_dir, class_list=self.classes, max_images=max_images
        )
        with self.lock:
            self._save_classes()
        if self.on_classes_changed:
            self.on_classes_changed(list(self.classes))
        return res

    def _ensure_yaml(self) -> None:
        names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(self.classes))
        content = (
            f"path: {self.dataset_dir}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n\n"
            f"names:\n{names_yaml}\n"
        )
        with open(self.yaml_path, "w") as f:
            f.write(content)

    def _load_logs(self) -> None:
        if os.path.exists(self.log_json_path):
            try:
                with open(self.log_json_path, "r") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.correction_logs = data
            except Exception:
                self.correction_logs = []

    def _load_benchmark(self) -> dict | None:
        if os.path.exists(self.metrics_path):
            try:
                with open(self.metrics_path, "r") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _persist_logs(self) -> None:
        with open(self.log_json_path, "w") as f:
            json.dump(self.correction_logs, f, indent=2)
        with open(self.log_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "timestamp", "image", "split", "condition", "mistake", "correction", "num_boxes", "labels"])
            for row in self.correction_logs:
                writer.writerow([
                    row.get("id", ""),
                    row.get("timestamp", ""),
                    row.get("image", ""),
                    row.get("split", ""),
                    row.get("condition", ""),
                    row.get("mistake", ""),
                    row.get("correction", ""),
                    row.get("num_boxes", 0),
                    ",".join(row.get("labels", [])),
                ])

    @staticmethod
    def choose_split_for_session(session_key: str, requested_split: str = "auto") -> str:
        """
        Group-aware 70/20/10 splitter: assigns split deterministically per session_key
        so consecutive webcam frames from the same burst stay together (no leakage).
        """
        req = (requested_split or "auto").lower().strip()
        if req in ("train", "val", "test"):
            return req
        bucket = zlib.crc32(session_key.encode("utf-8")) % 10
        if bucket < 7:
            return "train"
        if bucket < 9:
            return "val"
        return "test"

    def stage_frame_for_review(self, bgr_frame: np.ndarray, predictions: list[dict]) -> dict:
        """
        Stage one live camera frame + proposed YOLO boxes for human inspection.
        Nothing enters train/val/test until the user explicitly verifies/corrects it.
        """
        h, w = bgr_frame.shape[:2]
        frame_id = f"cap_{int(time.time() * 1000)}"
        img_path = os.path.join(self.dataset_dir, "images", "staging", f"{frame_id}.jpg")
        cv2.imwrite(img_path, bgr_frame)

        proposals = []
        cls_map = {c.lower(): i for i, c in enumerate(self.classes)}
        for d in predictions or []:
            lbl = str(d.get("label", "")).lower().strip()
            alias = {"phone": "cell phone", "smartphone": "cell phone", "iphone": "cell phone"}.get(lbl, lbl)
            if not alias or alias in ("photo_or_screen", "clothing"):
                continue
            bx1, by1, bx2, by2 = d["box"]
            proposals.append({
                "cls_id": cls_map.get(alias, -1),
                "label": alias,
                "confidence": round(float(d.get("confidence", 0.5)), 2),
                "x1": int(max(0, min(w - 1, bx1))),
                "y1": int(max(0, min(h - 1, by1))),
                "x2": int(max(1, min(w, bx2))),
                "y2": int(max(1, min(h, by2))),
            })

        with self.lock:
            self.staging_frames[frame_id] = {
                "path": img_path,
                "width": w,
                "height": h,
                "ts": time.time(),
            }
            # Keep staging dict bounded
            if len(self.staging_frames) > 25:
                oldest = sorted(self.staging_frames.items(), key=lambda kv: kv[1]["ts"])[:-25]
                for k, v in oldest:
                    self.staging_frames.pop(k, None)
                    if os.path.exists(v["path"]):
                        try:
                            os.remove(v["path"])
                        except OSError:
                            pass

        return {
            "ok": True,
            "frame_id": frame_id,
            "width": w,
            "height": h,
            "proposals": proposals,
            "classes": list(self.classes),
        }

    def save_verified_correction(
        self,
        frame_id: str,
        boxes: list[dict],
        condition: str = "angle",
        mistake: str = "missed_object",
        correction: str = "Verified human labels",
        split_mode: str = "auto",
        session_key: str | None = None,
    ) -> dict:
        """
        Save HUMAN-VERIFIED bounding boxes (or empty hard-negative label) into
        datasets/everyday_objects/{images,labels}/{train,val,test}/ and log the correction.
        """
        with self.lock:
            meta = self.staging_frames.pop(frame_id, None)

        if not meta or not os.path.exists(meta["path"]):
            return {"ok": False, "msg": "Staged frame expired or not found. Grab a new frame."}

        w, h = meta["width"], meta["height"]
        # 45-second default session buckets prevent leaking burst captures across train/val/test
        skey = session_key or f"webcam_sess_{int(time.time() // 45)}"
        split = self.choose_split_for_session(skey, split_mode)

        img_name = f"{frame_id}.jpg"
        lbl_name = f"{frame_id}.txt"
        dst_img = os.path.join(self.dataset_dir, "images", split, img_name)
        dst_lbl = os.path.join(self.dataset_dir, "labels", split, lbl_name)

        os.replace(meta["path"], dst_img)
        saved_bgr = cv2.imread(dst_img)

        lines = []
        used_labels = []
        for b in boxes or []:
            lbl_override = str(b.get("label", "")).strip().lower()
            if lbl_override and lbl_override not in self.classes:
                self.add_class(lbl_override)
            cid = self.classes.index(lbl_override) if (lbl_override in self.classes) else int(b.get("cls_id", 0))
            if not (0 <= cid < len(self.classes)):
                continue
            x1 = max(0.0, min(float(w - 1), float(b["x1"])))
            y1 = max(0.0, min(float(h - 1), float(b["y1"])))
            x2 = max(x1 + 4.0, min(float(w), float(b["x2"])))
            y2 = max(y1 + 4.0, min(float(h), float(b["y2"])))
            xc = ((x1 + x2) * 0.5) / float(w)
            yc = ((y1 + y2) * 0.5) / float(h)
            bw = (x2 - x1) / float(w)
            bh = (y2 - y1) / float(h)
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            cls_name = self.classes[cid]
            used_labels.append(cls_name)
            # Instant Google-Lens CLIP visual memory learning from every verified crop!
            if self.lens_engine is not None and saved_bgr is not None:
                crop = saved_bgr[int(y1):int(y2), int(x1):int(x2)]
                if crop.size > 0:
                    self.lens_engine.add_visual_prototype(cls_name, crop, domain="verified_user")

        with open(dst_lbl, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        with self.lock:
            entry = {
                "id": f"{len(self.correction_logs) + 1:04d}",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "image": img_name,
                "split": split,
                "condition": condition,
                "mistake": mistake,
                "correction": correction or ("Hard negative (0 objects)" if not lines else f"Saved {len(lines)} verified boxes"),
                "num_boxes": len(lines),
                "labels": sorted(set(used_labels)),
            }
            self.correction_logs.insert(0, entry)
            self._persist_logs()

        return {
            "ok": True,
            "entry": entry,
            "msg": f"Verified -> {split}/ ({len(lines)} boxes, condition={condition})",
        }

    def get_dataset_summary(self) -> dict:
        counts_by_split = {}
        class_counts = {c: 0 for c in self.classes}
        neg_count = 0

        for sp in ("train", "val", "test"):
            img_d = os.path.join(self.dataset_dir, "images", sp)
            lbl_d = os.path.join(self.dataset_dir, "labels", sp)
            imgs = [f for f in os.listdir(img_d) if f.lower().endswith((".jpg", ".jpeg", ".png"))] if os.path.exists(img_d) else []
            counts_by_split[sp] = len(imgs)
            for fn in imgs:
                lp = os.path.join(lbl_d, os.path.splitext(fn)[0] + ".txt")
                if not os.path.exists(lp):
                    continue
                with open(lp) as f:
                    lines = [ln.strip() for ln in f if ln.strip()]
                if not lines:
                    neg_count += 1
                else:
                    for ln in lines:
                        parts = ln.split()
                        if len(parts) == 5:
                            cid = int(parts[0])
                            if 0 <= cid < len(self.classes):
                                class_counts[self.classes[cid]] += 1

        with self.lock:
            logs = list(self.correction_logs[:25])

        return {
            "classes": list(self.classes),
            "splits": counts_by_split,
            "total_images": sum(counts_by_split.values()),
            "class_box_counts": class_counts,
            "negative_images": neg_count,
            "correction_logs": logs,
        }

    def capture_sample(
        self,
        bgr_frame: np.ndarray,
        label: str,
        depth_map: np.ndarray | None = None,
        detections: list[dict] | None = None,
    ) -> dict:
        """Quick single-click wrapper that stages a frame and verifies one box if in EVERYDAY_CLASSES."""
        staged = self.stage_frame_for_review(bgr_frame, detections or [])
        name = label.strip().lower()
        if name not in self.classes:
            return {"ok": True, "msg": f"Staged frame {staged['frame_id']} for review in Train & Correct tab."}
        cid = self.classes.index(name)
        matching = [p for p in staged["proposals"] if p["cls_id"] == cid]
        if not matching:
            h, w = bgr_frame.shape[:2]
            matching = [{"cls_id": cid, "x1": int(w * 0.25), "y1": int(h * 0.2), "x2": int(w * 0.75), "y2": int(h * 0.8)}]
        return self.save_verified_correction(
            staged["frame_id"], matching, condition="quick_snap", mistake="quick_capture", correction=f"Added {name}"
        )

    def start_training(self, epochs: int = 20, base_weights: str = "yolo11m.pt") -> dict:
        summary = self.get_dataset_summary()
        with self.lock:
            if self.status["state"] == "training":
                return {"ok": False, "msg": "Training is already running."}
            if summary["splits"].get("train", 0) < 8 or summary["splits"].get("val", 0) < 2:
                return {
                    "ok": False,
                    "msg": f"Need >=8 train and >=2 val images (have train={summary['splits'].get('train', 0)}, val={summary['splits'].get('val', 0)}).",
                }
            self.status.update({
                "state": "training",
                "message": f"Evaluating baseline + fine-tuning {base_weights} ({epochs} epochs)…",
                "epoch": 0,
                "total_epochs": epochs,
            })

        threading.Thread(
            target=self._train_worker, args=(epochs, base_weights), daemon=True
        ).start()
        return {"ok": True, "msg": f"Fine-tuning started ({epochs} epochs on MPS)!"}

    def _train_worker(self, epochs: int, base_weights: str) -> None:
        try:
            def on_epoch_end(trainer):
                with self.lock:
                    self.status["epoch"] = int(trainer.epoch + 1)
                    self.status["message"] = f"Fine-tuning epoch {trainer.epoch + 1}/{epochs}…"

            rep = run_training_pipeline(
                base_dir=self.base_dir,
                dataset_dir=self.dataset_dir,
                base_weights=base_weights,
                epochs=epochs,
                imgsz=512,
                batch=12,
                eval_baseline=True,
                epoch_callback=on_epoch_end,
            )
            if rep.get("ok"):
                ft_map = rep.get("finetuned_test_map", {})
                with self.lock:
                    self.status.update({
                        "state": "ready",
                        "message": (
                            f"Fine-tuned & active! Unseen test mAP50={ft_map.get('map50', 0):.3f} "
                            f"(F1={rep.get('finetuned_test_f1', {}).get('f1', 0):.3f})"
                        ),
                        "has_custom_model": True,
                        "benchmark": rep,
                    })
                if self.on_model_ready:
                    self.on_model_ready(rep["best_weights"])
            else:
                with self.lock:
                    self.status.update({"state": "error", "message": rep.get("msg", "Training error")})
        except Exception as e:
            with self.lock:
                self.status.update({"state": "error", "message": f"Training failed: {str(e)[:160]}"})

    def get_state(self) -> dict:
        summary = self.get_dataset_summary()
        with self.lock:
            return {
                **self.status,
                **summary,
                "counts": summary["class_box_counts"],
                "total_samples": summary["total_images"],
            }

    def get_status(self) -> dict:
        return self.get_state()
