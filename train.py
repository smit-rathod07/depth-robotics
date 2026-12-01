"""
Standalone Fine-Tuning & Unseen-Test Evaluation Pipeline (`train.py`)
=====================================================================
Trains YOLO11 on `/Users/smitrathod/depth-robotics/datasets/everyday_objects/`
using human-verified correction data, controlled lighting/angle/scale augmentations,
and evaluates generalization strictly against the held-out `test/` split.

Usage:
    ./venv/bin/python3 train.py --epochs 25 --base yolo11s.pt --eval-baseline
"""

import argparse
import json
import os
import shutil
import torch
from ultralytics import YOLO


EVERYDAY_CLASSES = ["keyboard", "mouse", "bottle", "laptop", "cell phone"]
COCO_TO_EVERYDAY = {
    66: 0,  # keyboard
    64: 1,  # mouse
    39: 2,  # bottle
    63: 3,  # laptop
    67: 4,  # cell phone
}


def remap_coco_labels_for_eval(src_labels_dir: str, dst_labels_dir: str) -> None:
    """Copy test labels unchanged (everyday IDs 0..4) for evaluation."""
    os.makedirs(dst_labels_dir, exist_ok=True)
    for fn in os.listdir(src_labels_dir):
        if fn.endswith(".txt"):
            shutil.copy2(os.path.join(src_labels_dir, fn), os.path.join(dst_labels_dir, fn))


def evaluate_baseline_coco_on_test(dataset_dir: str, coco_weights: str, imgsz: int = 480) -> dict:
    """
    Evaluate untouched general pretrained COCO detector strictly on the unseen `test/` split,
    mapping COCO classes {66:0, 64:1, 39:2, 63:3, 67:4} into 5-class IoU precision/recall & F1.
    """
    import cv2
    import numpy as np

    test_img_dir = os.path.join(dataset_dir, "images", "test")
    test_lbl_dir = os.path.join(dataset_dir, "labels", "test")
    imgs = sorted(f for f in os.listdir(test_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not imgs:
        return {"images": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "note": "No test images"}

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(coco_weights)

    tp, fp, fn = 0, 0, 0
    for fn_img in imgs:
        stem = os.path.splitext(fn_img)[0]
        img = cv2.imread(os.path.join(test_img_dir, fn_img))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = []
        lbl_p = os.path.join(test_lbl_dir, f"{stem}.txt")
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
                        gt_boxes.append((
                            cid,
                            (xc - bw * 0.5) * w,
                            (yc - bh * 0.5) * h,
                            (xc + bw * 0.5) * w,
                            (yc + bh * 0.5) * h,
                        ))

        res = model.predict(img, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for b in res.boxes:
                coco_id = int(b.cls[0])
                if coco_id in COCO_TO_EVERYDAY:
                    ev_id = COCO_TO_EVERYDAY[coco_id]
                    x1, y1, x2, y2 = map(float, b.xyxy[0].cpu().numpy())
                    preds.append((ev_id, float(b.conf[0]), x1, y1, x2, y2))

        matched_gt = set()
        for p_cid, _, px1, py1, px2, py2 in sorted(preds, key=lambda x: -x[1]):
            best_iou, best_gi = 0.0, -1
            for gi, (gcid, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                if gi in matched_gt or gcid != p_cid:
                    continue
                ix1, iy1 = max(px1, gx1), max(py1, gy1)
                ix2, iy2 = min(px2, gx2), min(py2, gy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = max(1e-6, (px2 - px1) * (py2 - py1) + (gx2 - gx1) * (gy2 - gy1) - inter)
                iou = inter / union
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= 0.50 and best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "model": os.path.basename(coco_weights),
        "images": len(imgs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def run_training_pipeline(
    base_dir: str,
    dataset_dir: str,
    base_weights: str = "yolo11n.pt",
    epochs: int = 25,
    imgsz: int = 480,
    batch: int = 8,
    eval_baseline: bool = True,
    epoch_callback=None,
) -> dict:
    """Fine-tune pretrained YOLO on `train/`, select best on `val/`, evaluate unseen `test/`."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    weights_dir = os.path.join(base_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    best_out = os.path.join(weights_dir, "everyday_best.pt")
    legacy_out = os.path.join(base_dir, "custom_yolo.pt")

    base_pt = os.path.join(base_dir, base_weights)
    if not os.path.exists(base_pt):
        base_pt = base_weights

    baseline_test = None
    if eval_baseline:
        coco_m = os.path.join(base_dir, "yolo11m.pt")
        baseline_test = evaluate_baseline_coco_on_test(
            dataset_dir, coco_m if os.path.exists(coco_m) else "yolo11m.pt", imgsz=imgsz
        )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(base_pt)
    if epoch_callback is not None:
        model.add_callback("on_train_epoch_end", epoch_callback)

    # Transfer-learning safe defaults: freeze backbone (layers 0..9) so small correction
    # datasets don't destroy pretrained visual features, use smooth cosine LR + realistic augs.
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=os.path.join(base_dir, "runs"),
        name="everyday_finetune",
        exist_ok=True,
        freeze=10,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.05,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.50,
        hsv_v=0.40,
        degrees=8.0,
        translate=0.10,
        scale=0.40,
        fliplr=0.5,
        mosaic=0.35,
        mixup=0.0,
        patience=20,
        verbose=False,
        plots=False,
    )

    run_best = os.path.join(base_dir, "runs", "everyday_finetune", "weights", "best.pt")
    if not os.path.exists(run_best):
        return {"ok": False, "msg": "Training completed without best.pt"}

    shutil.copy2(run_best, best_out)
    shutil.copy2(run_best, legacy_out)

    # Evaluate fine-tuned model on UNSEEN test/ split
    ft_model = YOLO(best_out)
    test_imgs = [f for f in os.listdir(os.path.join(dataset_dir, "images", "test")) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    test_metrics = {}
    if test_imgs:
        m = ft_model.val(data=yaml_path, split="test", imgsz=imgsz, device=device, verbose=False, plots=False)
        test_metrics = {
            "test_images": len(test_imgs),
            "map50": round(float(m.box.map50), 4),
            "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4),
            "recall": round(float(m.box.mr), 4),
        }

    # Also compute exact 5-class F1 on unseen test split cleanly for apple-to-apple comparison vs COCO baseline
    ft_f1 = _eval_yolo_f1_on_test(dataset_dir, ft_model, imgsz=imgsz, device=device)

    report = {
        "ok": True,
        "base_weights": os.path.basename(base_pt),
        "epochs": epochs,
        "best_weights": best_out,
        "baseline_coco_test": baseline_test,
        "finetuned_test_map": test_metrics,
        "finetuned_test_f1": ft_f1,
    }
    with open(os.path.join(dataset_dir, "benchmark_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def _eval_yolo_f1_on_test(dataset_dir: str, model: YOLO, imgsz: int = 480, device: str = "mps") -> dict:
    import cv2

    test_img_dir = os.path.join(dataset_dir, "images", "test")
    test_lbl_dir = os.path.join(dataset_dir, "labels", "test")
    imgs = sorted(f for f in os.listdir(test_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    tp, fp, fn = 0, 0, 0
    for fn_img in imgs:
        stem = os.path.splitext(fn_img)[0]
        img = cv2.imread(os.path.join(test_img_dir, fn_img))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = []
        lbl_p = os.path.join(test_lbl_dir, f"{stem}.txt")
        if os.path.exists(lbl_p):
            with open(lbl_p) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
                        gt_boxes.append((
                            cid,
                            (xc - bw * 0.5) * w,
                            (yc - bh * 0.5) * h,
                            (xc + bw * 0.5) * w,
                            (yc + bh * 0.5) * h,
                        ))
        res = model.predict(img, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for b in res.boxes:
                preds.append((int(b.cls[0]), float(b.conf[0]), *map(float, b.xyxy[0].cpu().numpy())))
        matched_gt = set()
        for p_cid, _, px1, py1, px2, py2 in sorted(preds, key=lambda x: -x[1]):
            best_iou, best_gi = 0.0, -1
            for gi, (gcid, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                if gi in matched_gt or gcid != p_cid:
                    continue
                ix1, iy1 = max(px1, gx1), max(py1, gy1)
                ix2, iy2 = min(px2, gx2), min(py2, gy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = max(1e-6, (px2 - px1) * (py2 - py1) + (gx2 - gx1) * (gy2 - gy1) - inter)
                iou = inter / union
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= 0.50 and best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / max(1e-6, prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "images": len(imgs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--base", default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=480)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-baseline", action="store_true")
    args = parser.parse_args()

    ds_dir = os.path.join(args.base_dir, "datasets", "everyday_objects")
    rep = run_training_pipeline(
        base_dir=args.base_dir,
        dataset_dir=ds_dir,
        base_weights=args.base,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        eval_baseline=args.eval_baseline,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
