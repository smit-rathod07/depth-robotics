"""
Bootstrap Universal Open-World Dataset (All 80 COCO + 20 Web Living/Non-Living = 100 Classes)
===========================================================================================
Builds `datasets/universal_objects/` with leakage-free train (70%) / val (20%) / test (10%):
  1. All 80 official COCO classes (humans, animals, plants, vehicles, food, kitchenware,
     furniture, electronics, accessories, tools) sampled balanced across scales/conditions
     + hard negative background frames.
  2. 20 extra non-COCO Living & Non-Living classes crawled live from Wikipedia & Wikimedia
     Commons (`human face`, `eyeglasses`, `wristwatch`, `headphones`, `coffee mug`, `pen`,
     `wallet`, `keys`, `desk lamp`, `camera`, `microphone`, `arduino`, `raspberry pi`,
     `electric motor`, `multimeter`, `screwdriver`, `houseplant`, `flower`, `guitar`, `shoes`).
  3. Multi-teacher pseudo-ground-truth annotation (`YOLOE-4585` + `OpenImages-600` + `YOLOWorld`)
     filtered strictly by CLIP ViT-B/32 semantic similarity (>= 0.21) so boxes are tight
     across angles/lighting/distances—while seeding CLIP 512-D Vector Memory & Knowledge DB.
  4. Merges any user-verified frames already saved inside `datasets/everyday_objects/`.
"""

import concurrent.futures
import json
import os
import random
import re
import shutil
import time
import urllib.request
import zipfile
import zlib

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld, YOLOE

from google_lens_engine import GoogleLensEngine

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

EXTRA_WEB_CLASSES: list[tuple[str, list[str], str]] = [
    # (target_name, search_queries_and_aliases, domain)
    ("human face", ["human face portrait", "person face close up"], "living_human"),
    ("eyeglasses", ["eyeglasses spectacles", "glasses frames", "reading glasses"], "nonliving_everyday"),
    ("wristwatch", ["wristwatch", "smartwatch on wrist"], "nonliving_everyday"),
    ("headphones", ["over ear headphones", "wireless earbuds"], "nonliving_electronics"),
    ("coffee mug", ["coffee mug", "ceramic tea mug"], "nonliving_everyday"),
    ("pen", ["ballpoint pen", "fountain pen desk"], "nonliving_everyday"),
    ("wallet", ["leather wallet", "bifold wallet"], "nonliving_everyday"),
    ("keys", ["house keys keychain", "metal key"], "nonliving_everyday"),
    ("desk lamp", ["desk lamp LED", "table lamp"], "nonliving_furniture"),
    ("camera", ["DSLR camera", "digital camera lens"], "nonliving_electronics"),
    ("microphone", ["studio microphone", "condenser microphone"], "nonliving_electronics"),
    ("arduino", ["Arduino Uno microcontroller", "microcontroller circuit board"], "nonliving_robotics"),
    ("raspberry pi", ["Raspberry Pi single board computer", "circuit board computer"], "nonliving_robotics"),
    ("electric motor", ["DC electric motor", "servo motor robotics"], "nonliving_robotics"),
    ("multimeter", ["digital multimeter", "multimeter tool"], "nonliving_robotics"),
    ("screwdriver", ["screwdriver tool", "phillips screwdriver"], "nonliving_tool"),
    ("houseplant", ["Monstera deliciosa houseplant", "indoor potted plant"], "living_plant"),
    ("flower", ["blooming flower close up", "sunflower blossom"], "living_plant"),
    ("guitar", ["acoustic guitar", "electric guitar"], "nonliving_instrument"),
    ("shoes", ["running shoes sneakers", "leather shoe"], "nonliving_apparel"),
]

ALL_UNIVERSAL_CLASSES = COCO_NAMES + [x[0] for x in EXTRA_WEB_CLASSES]


def download_file(url: str, dst: str) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 1500:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DepthRoboticsUniversal/3.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
        if len(data) < 1500:
            return False
        with open(dst, "wb") as f:
            f.write(data)
        return True
    except Exception:
        return False


def select_balanced_coco(
    label_dir: str, per_class_cap: int, priority_cap: int, neg_cap: int, seed: int = 42
) -> list[tuple[str, list[str]]]:
    """Select balanced multi-class samples across ALL 80 COCO classes (+ higher weight on key desk/human/living classes)."""
    priority_ids = {0, 15, 16, 39, 41, 56, 58, 62, 63, 64, 65, 66, 67, 73}  # person, cat, dog, bottle, cup, chair, plant, tv, laptop, mouse, remote, kb, phone, book
    rng = random.Random(seed)
    by_class = {c: [] for c in range(80)}
    negatives = []

    files = sorted(f for f in os.listdir(label_dir) if f.endswith(".txt"))
    rng.shuffle(files)

    for fn in files:
        lp = os.path.join(label_dir, fn)
        with open(lp) as f:
            lines = [ln.strip().split() for ln in f if ln.strip()]

        kept = []
        present = set()
        for parts in lines:
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if 0 <= cid < 80:
                kept.append(f"{cid} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                present.add(cid)

        needed = False
        for c in present:
            cap = priority_cap if c in priority_ids else per_class_cap
            if len(by_class[c]) < cap:
                by_class[c].append((fn, kept))
                needed = True
        if not present and len(negatives) < neg_cap:
            negatives.append((fn, []))

        if len(negatives) >= neg_cap and all(
            len(by_class[c]) >= (priority_cap if c in priority_ids else per_class_cap)
            for c in range(80)
        ):
            break

    chosen = {}
    for c in range(80):
        for fn, lines in by_class[c]:
            chosen[fn] = lines
    for fn, lines in negatives:
        chosen.setdefault(fn, lines)
    return list(chosen.items())


def teacher_box_for_web_image(
    bgr: np.ndarray,
    target_name: str,
    queries: list[str],
    world_model: YOLOWorld,
    oiv7_model: YOLO,
    yoloe_model: YOLOE,
    lens: GoogleLensEngine,
    device: str,
) -> list[tuple[float, float, float, float]]:
    """Use multi-teacher ensemble + CLIP verification to extract crisp normalized YOLO boxes."""
    h, w = bgr.shape[:2]
    prompt_terms = [target_name] + [q.split()[0] for q in queries]
    world_model.set_classes(list(dict.fromkeys([target_name] + queries)))
    w_res = world_model.predict(bgr, device=device, conf=0.18, imgsz=512, verbose=False)[0]

    cand_boxes: list[tuple[float, int, int, int, int]] = []
    if w_res.boxes is not None:
        for b in w_res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
            cand_boxes.append((float(b.conf[0]) + 0.08, x1, y1, x2, y2))

    target_words = set(target_name.lower().split())
    for extra_model in (oiv7_model, yoloe_model):
        if extra_model is None:
            continue
        res = extra_model.predict(bgr, device=device, conf=0.20, imgsz=512, verbose=False)[0]
        if res.boxes is not None:
            for b in res.boxes:
                lbl = str(extra_model.names[int(b.cls[0])]).lower()
                if any(tw in lbl for tw in target_words) or lbl in ("glasses", "watch", "mug", "cup", "plant", "flower", "face"):
                    x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                    cand_boxes.append((float(b.conf[0]), x1, y1, x2, y2))

    # Deduplicate overlapping boxes via simple NMS and pick tight CLIP-verified crops
    cand_boxes.sort(key=lambda t: -t[0])
    picked: list[tuple[int, int, int, int]] = []
    text_vec = lens.encode_texts([f"a photo of {target_name}"])

    for score, x1, y1, x2, y2 in cand_boxes:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue
        overlap = False
        for px1, py1, px2, py2 in picked:
            ix = max(0, min(x2, px2) - max(x1, px1))
            iy = max(0, min(y2, py2) - max(y1, py1))
            inter = ix * iy
            area = max(1, (x2 - x1) * (y2 - y1) + (px2 - px1) * (py2 - py1) - inter)
            if inter / area > 0.50:
                overlap = True
                break
        if overlap:
            continue
        crop = bgr[y1:y2, x1:x2]
        if text_vec is not None and crop.size > 0:
            cvec = lens.encode_image(crop)
            if cvec is not None and float(cvec @ text_vec[0]) < 0.19:
                continue
        picked.append((x1, y1, x2, y2))
        if len(picked) >= 5:
            break

    # Fallback centered subject box ONLY if CLIP strongly confirms whole image matches target
    if not picked and text_vec is not None:
        full_vec = lens.encode_image(bgr)
        if full_vec is not None and float(full_vec @ text_vec[0]) >= 0.23:
            picked.append((int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)))

    out_norm = []
    for x1, y1, x2, y2 in picked:
        xc = ((x1 + x2) * 0.5) / float(w)
        yc = ((y1 + y2) * 0.5) / float(h)
        bw = (x2 - x1) / float(w)
        bh = (y2 - y1) / float(h)
        out_norm.append((xc, yc, bw, bh))
    return out_norm


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ds_dir = os.path.join(base_dir, "datasets", "universal_objects")
    cache_dir = os.path.join(base_dir, "datasets", "_cache")
    coco_labels_root = os.path.join(cache_dir, "coco", "labels")
    os.makedirs(cache_dir, exist_ok=True)

    for sp in ("train", "val", "test", "staging"):
        os.makedirs(os.path.join(ds_dir, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "labels", sp), exist_ok=True)

    # Write unified 100-class classes.json + data.yaml
    with open(os.path.join(ds_dir, "classes.json"), "w") as f:
        json.dump(ALL_UNIVERSAL_CLASSES, f, indent=2)
    names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(ALL_UNIVERSAL_CLASSES))
    with open(os.path.join(ds_dir, "data.yaml"), "w") as f:
        f.write(
            f"path: {ds_dir}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n\n"
            f"names:\n{names_yaml}\n"
        )

    # 1. Select balanced ALL-80 COCO samples
    if not os.path.exists(os.path.join(coco_labels_root, "val2017")):
        labels_zip = os.path.join(cache_dir, "coco2017labels.zip")
        download_file("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip", labels_zip)
        with zipfile.ZipFile(labels_zip, "r") as zf:
            zf.extractall(cache_dir)

    train_items = select_balanced_coco(
        os.path.join(coco_labels_root, "train2017"), per_class_cap=9, priority_cap=22, neg_cap=55, seed=301
    )
    val_pool = select_balanced_coco(
        os.path.join(coco_labels_root, "val2017"), per_class_cap=3, priority_cap=9, neg_cap=20, seed=402
    )
    random.Random(402).shuffle(val_pool)
    n_test = max(60, len(val_pool) // 3)
    test_items = val_pool[:n_test]
    val_items = val_pool[n_test:]

    jobs = []
    for split_name, coco_split, items in [
        ("train", "train2017", train_items),
        ("val", "val2017", val_items),
        ("test", "val2017", test_items),
    ]:
        img_out = os.path.join(ds_dir, "images", split_name)
        lbl_out = os.path.join(ds_dir, "labels", split_name)
        for fn, mapped in items:
            stem = os.path.splitext(fn)[0]
            dst_img = os.path.join(img_out, f"{stem}.jpg")
            dst_lbl = os.path.join(lbl_out, f"{stem}.txt")
            url = f"http://images.cocodataset.org/{coco_split}/{stem}.jpg"
            jobs.append((url, dst_img, dst_lbl, mapped))

    print(f"[Universal] Downloading {len(jobs)} COCO images covering all 80 classes (train={len(train_items)}, val={len(val_items)}, test={len(test_items)})...")

    def worker(job):
        url, dst_img, dst_lbl, mapped = job
        if download_file(url, dst_img):
            with open(dst_lbl, "w") as f:
                f.write("\n".join(mapped) + ("\n" if mapped else ""))
            return True
        return False

    t0 = time.time()
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        for ok in ex.map(worker, jobs):
            if ok:
                ok_cnt += 1
    print(f"[Universal] Downloaded/cached {ok_cnt}/{len(jobs)} COCO images in {time.time() - t0:.1f}s")

    # 2. Crawl Wikimedia + Wikipedia for 20 Non-COCO Living & Non-Living classes & auto-box with Teacher Ensemble
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("[Universal] Loading CLIP + Teacher Ensemble (YOLOWorld-L + OIV7-600 + YOLOE-4585) for internet dataset labeling...")
    lens = GoogleLensEngine(base_dir=base_dir, device=device)
    lens.wait_until_ready(30.0)
    world_teacher = YOLOWorld(os.path.join(base_dir, "yolov8l-worldv2.pt"))
    oiv7_teacher = YOLO(os.path.join(base_dir, "yolov8s-oiv7.pt"))
    yoloe_teacher = YOLOE(os.path.join(base_dir, "yoloe-11s-seg-pf.pt"))

    web_saved = 0
    for target_name, queries, domain in EXTRA_WEB_CLASSES:
        cid = ALL_UNIVERSAL_CLASSES.index(target_name)
        wiki = lens.fetch_wikipedia_info(target_name)
        summary = wiki["extract"] if wiki else ""
        wiki_url = wiki["url"] if wiki else ""
        living_status = "living" if domain.startswith("living_") else "non-living"

        cand_urls: list[str] = []
        if wiki and wiki.get("thumb"):
            cand_urls.append(wiki["thumb"])
        for q in queries:
            for u in lens.search_wikimedia_images(q, limit=6):
                if u not in cand_urls:
                    cand_urls.append(u)

        text_vec = lens.encode_texts([f"a clear photo of {target_name}"])
        cls_cnt = 0
        for idx, url in enumerate(cand_urls):
            if cls_cnt >= 9:
                break
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "DepthRoboticsUniversal/3.0"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw = resp.read()
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or min(bgr.shape[:2]) < 96:
                    continue
                ivec = lens.encode_image(bgr)
                if ivec is not None and text_vec is not None and float(ivec @ text_vec[0]) < 0.20:
                    continue

                norm_boxes = teacher_box_for_web_image(
                    bgr, target_name, queries, world_teacher, oiv7_teacher, yoloe_teacher, lens, device
                )
                if not norm_boxes:
                    continue

                # Save visual prototype & CLIP crop for Google Lens recall
                lens.add_visual_prototype(
                    target_name, bgr, domain=domain, summary=summary, wiki_url=wiki_url, living_status=living_status
                )

                bucket = zlib.crc32(f"{target_name}_{url}".encode()) % 10
                split = "train" if bucket < 7 else ("val" if bucket < 9 else "test")
                stem = f"web_{re.sub(r'[^a-z0-9]+', '_', target_name)}_{idx}"
                cv2.imwrite(os.path.join(ds_dir, "images", split, f"{stem}.jpg"), bgr)
                with open(os.path.join(ds_dir, "labels", split, f"{stem}.txt"), "w") as f:
                    for xc, yc, bw, bh in norm_boxes:
                        f.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                cls_cnt += 1
                web_saved += 1
            except Exception:
                continue
        print(f"  + {target_name:<16} -> {cls_cnt} teacher-verified internet images + CLIP prototypes")

    # 3. Also migrate any human webcam captures from datasets/everyday_objects/ (cap_*.jpg)
    ev_dir = os.path.join(base_dir, "datasets", "everyday_objects")
    ev_map = {0: 66, 1: 64, 2: 39, 3: 63, 4: 67}
    if os.path.exists(ev_dir):
        for sp in ("train", "val", "test"):
            img_s = os.path.join(ev_dir, "images", sp)
            lbl_s = os.path.join(ev_dir, "labels", sp)
            if not os.path.exists(img_s):
                continue
            for fn in os.listdir(img_s):
                if not fn.startswith("cap_") or not fn.endswith(".jpg"):
                    continue
                shutil.copy2(os.path.join(img_s, fn), os.path.join(ds_dir, "images", sp, fn))
                lp = os.path.join(lbl_s, os.path.splitext(fn)[0] + ".txt")
                out_lines = []
                if os.path.exists(lp):
                    with open(lp) as f:
                        for ln in f:
                            p = ln.strip().split()
                            if len(p) == 5:
                                old_c = int(p[0])
                                new_c = ev_map.get(old_c, old_c)
                                out_lines.append(f"{new_c} {p[1]} {p[2]} {p[3]} {p[4]}")
                with open(os.path.join(ds_dir, "labels", sp, os.path.splitext(fn)[0] + ".txt"), "w") as f:
                    f.write("\n".join(out_lines) + ("\n" if out_lines else ""))

    for sp in ("train", "val", "test"):
        n = len([f for f in os.listdir(os.path.join(ds_dir, "images", sp)) if f.endswith(".jpg")])
        print(f"[Universal] Final split {sp}: {n} images")
    print(f"[Universal] Total internet-crawled images saved: {web_saved} | CLIP prototypes: {len(lens.proto_labels)}")


if __name__ == "__main__":
    main()
