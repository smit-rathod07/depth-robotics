"""
Standalone Universal Fine-Tuning & Unseen-Test Evaluation Pipeline (`train.py`)
=============================================================================
Trains YOLO11 on `/Users/smitrathod/depth-robotics/datasets/universal_objects/`
(all 80 COCO classes + 20 internet-learned living/non-living classes + human-verified
correction data) with controlled lighting/angle/scale/mosaic augmentations, and
evaluates generalization strictly against the held-out `test/` split.

Usage:
    ./venv/bin/python3 train.py --epochs 25 --base yolo11m.pt --imgsz 512 --eval-baseline
"""

import argparse
import json
import os
import shutil
import cv2
import torch
from ultralytics import YOLO


EVERYDAY_CLASSES = ["keyboard", "mouse", "bottle", "laptop", "cell phone"]


def _load_dataset_names(dataset_dir: str) -> list[str]:
    """Load ordered class names from dataset `classes.json` or fallback to EVERYDAY_CLASSES."""
    cpath = os.path.join(dataset_dir, "classes.json")
    if os.path.exists(cpath):
        try:
            with open(cpath) as f:
                arr = json.load(f)
            if isinstance(arr, list) and arr:
                return [str(x).strip().lower() for x in arr]
        except Exception:
            pass
    return list(EVERYDAY_CLASSES)


def _evaluate_model_f1_on_test(
    dataset_dir: str,
    model: YOLO,
    label_remapper: dict[int, int] | None = None,
    imgsz: int = 512,
    device: str = "mps",
    conf: float = 0.25,
) -> dict:
    """Compute IoU>=0.50 precision, recall, and F1 on the held-out unseen `test/` split."""
    test_img_dir = os.path.join(dataset_dir, "images", "test")
    test_lbl_dir = os.path.join(dataset_dir, "labels", "test")
    imgs = sorted(f for f in os.listdir(test_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not imgs:
        return {"images": 0, "tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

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

        res = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for b in res.boxes:
                raw_cid = int(b.cls[0])
                mapped_cid = label_remapper.get(raw_cid, -1) if label_remapper is not None else raw_cid
                if mapped_cid >= 0:
                    x1, y1, x2, y2 = map(float, b.xyxy[0].cpu().numpy())
                    preds.append((mapped_cid, float(b.conf[0]), x1, y1, x2, y2))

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


def evaluate_baseline_coco_on_test(dataset_dir: str, coco_weights: str, imgsz: int = 512) -> dict:
    """Evaluate untouched pretrained COCO detector on the held-out unseen `test/` split by class name."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(coco_weights)
    ds_names = _load_dataset_names(dataset_dir)
    name_to_ds_cid = {n: i for i, n in enumerate(ds_names)}
    remapper = {}
    for coco_cid, cname in model.names.items():
        low = str(cname).strip().lower()
        if low in name_to_ds_cid:
            remapper[int(coco_cid)] = name_to_ds_cid[low]

    res = _evaluate_model_f1_on_test(dataset_dir, model, label_remapper=remapper, imgsz=imgsz, device=device)
    res["model"] = os.path.basename(coco_weights)
    res["covered_classes"] = len(remapper)
    return res


def run_training_pipeline(
    base_dir: str,
    dataset_dir: str,
    base_weights: str = "yolo11m.pt",
    epochs: int = 40,
    imgsz: int = 512,
    batch: int = 16,
    freeze: int = 8,
    eval_baseline: bool = True,
    epoch_callback=None,
) -> dict:
    """Fine-tune pretrained YOLO on `train/`, select best on `val/`, and evaluate unseen `test/`."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    weights_dir = os.path.join(base_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    univ_out = os.path.join(weights_dir, "universal_best.pt")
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
    else:
        def _log_ep(trainer):
            m50 = getattr(trainer, "metrics", {}).get("metrics/mAP50(B)", 0.0)
            print(f"[Train] Epoch {trainer.epoch + 1}/{epochs} | val mAP50={m50:.4f}", flush=True)
        model.add_callback("on_fit_epoch_end", _log_ep)

    # Discriminative fine-tuning at 512px with multi-condition scale/lighting/mosaic augmentation
    # while freezing only early low-level edge blocks (0..5) so new 100-class semantics adapt cleanly.
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=os.path.join(base_dir, "runs"),
        name="universal_finetune",
        exist_ok=True,
        freeze=freeze,
        optimizer="AdamW",
        lr0=0.0006,
        lrf=0.04,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.45,
        degrees=10.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.5,
        mosaic=0.55,
        mixup=0.08,
        patience=20,
        verbose=False,
        plots=False,
    )

    run_best = os.path.join(base_dir, "runs", "universal_finetune", "weights", "best.pt")
    if not os.path.exists(run_best):
        return {"ok": False, "msg": "Training completed without best.pt"}

    shutil.copy2(run_best, univ_out)
    shutil.copy2(run_best, best_out)
    shutil.copy2(run_best, legacy_out)

    ft_model = YOLO(univ_out)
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

    ft_f1 = _evaluate_model_f1_on_test(dataset_dir, ft_model, imgsz=imgsz, device=device)
    ds_names = _load_dataset_names(dataset_dir)

    report = {
        "ok": True,
        "dataset": os.path.basename(dataset_dir),
        "num_classes": len(ds_names),
        "base_weights": os.path.basename(base_pt),
        "epochs": epochs,
        "imgsz": imgsz,
        "best_weights": univ_out,
        "baseline_coco_test": baseline_test,
        "finetuned_test_map": test_metrics,
        "finetuned_test_f1": ft_f1,
    }
    with open(os.path.join(dataset_dir, "benchmark_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--dataset", default="universal_objects")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--base", default="yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=8)
    parser.add_argument("--eval-baseline", action="store_true")
    args = parser.parse_args()

    ds_dir = os.path.join(args.base_dir, "datasets", args.dataset)
    if not os.path.exists(os.path.join(ds_dir, "data.yaml")):
        ds_dir = os.path.join(args.base_dir, "datasets", "everyday_objects")
    rep = run_training_pipeline(
        base_dir=args.base_dir,
        dataset_dir=ds_dir,
        base_weights=args.base,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        eval_baseline=args.eval_baseline,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
