"""
Professional Multi-Condition Dataset Expander (`expand_pro_dataset.py`)
=====================================================================
Expands `datasets/openworld_20/` into a heavily trained multi-condition dataset:
  - Crawls diverse Wikimedia Commons photos across varied angles, lighting,
    distances, and cluttered scenes for all 20 Open-World Living & Non-Living
    classes + 5 professional lab/industrial classes (`soldering iron`,
    `pcb circuit board`, `oscilloscope`, `drone`, `safety helmet`).
  - Annotates crisp bounding boxes using multi-teacher consensus (`YOLOWorld-L` +
    `OIV7-600` + `YOLOE-4585`) verified by `CLIP ViT-B/32` semantic similarity.
  - Balances leakage-free `train/ (70%) / val/ (20%) / test/ (10%)` splits
    and saves rich 512-D CLIP Vector Memory prototypes for zero-shot Google Lens.
"""

import json
import os
import re
import time
import urllib.parse
import zlib

import cv2
import numpy as np
import requests
import torch
from ultralytics import YOLO, YOLOWorld, YOLOE

from bootstrap_universal_dataset import teacher_box_for_web_image
from google_lens_engine import GoogleLensEngine

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "DepthRoboticsLab/4.1 (https://github.com/smit-rathod07/depth-robotics)"})


def polite_commons_search(query: str, limit: int = 12) -> list[str]:
    time.sleep(0.35)
    api = (
        "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrnamespace=6&gsrlimit={limit * 2}&gsrsearch="
        + urllib.parse.quote(f"{query} filetype:bitmap")
        + "&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json"
    )
    for attempt in range(2):
        try:
            r = SESSION.get(api, timeout=10)
            if r.status_code == 429:
                time.sleep(3.0)
                continue
            data = r.json()
            pages = (data.get("query") or {}).get("pages") or {}
            out = []
            for p in pages.values():
                infos = p.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                if ii.get("mime") in ("image/jpeg", "image/png", "image/webp"):
                    u = ii.get("thumburl") or ii.get("url")
                    if u:
                        out.append(u)
                if len(out) >= limit:
                    break
            return out
        except Exception:
            time.sleep(0.5)
    return []

PRO_CLASS_QUERIES: list[tuple[str, list[str], str]] = [
    ("human face", ["human face portrait", "person headshot close up", "smiling person face", "side profile human face"], "living_human"),
    ("eyeglasses", ["eyeglasses spectacles", "glasses frames", "reading glasses on desk", "sunglasses closeup"], "nonliving_everyday"),
    ("wristwatch", ["wristwatch on wrist", "analog wristwatch", "digital smartwatch", "luxury wristwatch closeup"], "nonliving_everyday"),
    ("headphones", ["over ear headphones", "wireless headphones", "gaming headset", "in ear earbuds"], "nonliving_electronics"),
    ("coffee mug", ["coffee mug", "ceramic tea mug", "coffee cup on table", "travel mug"], "nonliving_everyday"),
    ("pen", ["ballpoint pen", "fountain pen desk", "marker pen stationery", "pencil pen closeup"], "nonliving_everyday"),
    ("wallet", ["leather wallet", "bifold wallet open", "pocket wallet", "card holder wallet"], "nonliving_everyday"),
    ("keys", ["house keys keychain", "metal keys bunch", "car key fob", "brass door key"], "nonliving_everyday"),
    ("desk lamp", ["desk lamp LED", "table lamp modern", "articulated desk lamp", "reading lamp"], "nonliving_furniture"),
    ("camera", ["DSLR camera lens", "mirrorless digital camera", "vintage film camera", "webcam camera"], "nonliving_electronics"),
    ("microphone", ["studio condenser microphone", "dynamic microphone stage", "USB desktop microphone", "podcast mic"], "nonliving_electronics"),
    ("arduino", ["Arduino Uno board", "Arduino Nano microcontroller", "Arduino electronics project", "breadboard Arduino"], "nonliving_robotics"),
    ("raspberry pi", ["Raspberry Pi board", "Raspberry Pi single board computer", "Raspberry Pi 4 GPIO", "mini linux board"], "nonliving_robotics"),
    ("electric motor", ["DC electric motor", "servo motor hobby", "stepper motor CNC", "brushless motor drone"], "nonliving_robotics"),
    ("multimeter", ["digital multimeter", "multimeter electrical test", "clamp multimeter", "fluke multimeter"], "nonliving_robotics"),
    ("screwdriver", ["phillips screwdriver tool", "flathead screwdriver", "precision screwdriver set", "insulated screwdriver"], "nonliving_tool"),
    ("houseplant", ["Monstera deliciosa houseplant", "potted indoor plant", "succulent houseplant", "fern potted plant"], "living_plant"),
    ("flower", ["blooming flower close up", "sunflower blossom", "rose flower garden", "daisy flower"], "living_plant"),
    ("guitar", ["acoustic guitar", "electric guitar", "classical guitar", "guitar closeup"], "nonliving_instrument"),
    ("shoes", ["running shoes sneakers", "athletic sneaker side", "leather dress shoes", "hiking boots"], "nonliving_apparel"),
    # 5 Professional Engineering & Safety Classes
    ("soldering iron", ["soldering iron electronics", "soldering station tip", "soldering pcb"], "nonliving_tool"),
    ("pcb circuit board", ["printed circuit board PCB", "electronic motherboard PCB", "SMD circuit board"], "nonliving_robotics"),
    ("oscilloscope", ["digital storage oscilloscope", "oscilloscope screen waveform", "benchtop oscilloscope"], "nonliving_robotics"),
    ("drone", ["quadcopter drone flying", "DJI camera drone", "FPV racing drone"], "nonliving_robotics"),
    ("safety helmet", ["yellow hard hat construction", "industrial safety helmet", "hard hat PPE"], "nonliving_safety"),
]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ds_dir = os.path.join(base_dir, "datasets", "openworld_20")
    for sp in ("train", "val", "test", "staging"):
        os.makedirs(os.path.join(ds_dir, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(ds_dir, "labels", sp), exist_ok=True)

    classes = [x[0] for x in PRO_CLASS_QUERIES]
    with open(os.path.join(ds_dir, "classes.json"), "w") as f:
        json.dump(classes, f, indent=2)
    with open(os.path.join(ds_dir, "data.yaml"), "w") as f:
        f.write(f"path: {ds_dir}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: {c}\n")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    lens = GoogleLensEngine(base_dir=base_dir, device=device)
    lens.wait_until_ready(30.0)
    world_teacher = YOLOWorld(os.path.join(base_dir, "yolov8l-worldv2.pt"))
    oiv7_teacher = YOLO(os.path.join(base_dir, "yolov8s-oiv7.pt"))
    yoloe_teacher = YOLOE(os.path.join(base_dir, "yoloe-11s-seg-pf.pt"))

    target_per_class = 18
    added_total = 0

    for cid, (target_name, queries, domain) in enumerate(PRO_CLASS_QUERIES):
        slug = re.sub(r"[^a-z0-9]+", "_", target_name)
        existing = 0
        for sp in ("train", "val", "test"):
            existing += len([
                f for f in os.listdir(os.path.join(ds_dir, "images", sp))
                if f.startswith(f"web_{slug}_") or f.startswith(f"pro_{slug}_")
            ])
        if existing >= target_per_class:
            print(f"  = {target_name:<18} already has {existing} samples")
            continue

        wiki = lens.fetch_wikipedia_info(target_name)
        summary = wiki["extract"] if wiki else ""
        wiki_url = wiki["url"] if wiki else ""
        living_status = "living" if domain.startswith("living_") else "non-living"

        urls: list[str] = []
        if wiki and wiki.get("thumb"):
            urls.append(wiki["thumb"])
        for q in queries[:3]:
            for u in polite_commons_search(q, limit=8):
                if u not in urls:
                    urls.append(u)

        text_vec = lens.encode_texts([f"a clear photo of {target_name}"])
        cnt = existing
        for idx, url in enumerate(urls):
            if cnt >= target_per_class:
                break
            bucket = zlib.crc32(f"pro_{target_name}_{url}".encode()) % 10
            sp = "train" if bucket < 7 else ("val" if bucket < 9 else "test")
            stem = f"pro_{slug}_{idx}"
            img_out = os.path.join(ds_dir, "images", sp, f"{stem}.jpg")
            lbl_out = os.path.join(ds_dir, "labels", sp, f"{stem}.txt")
            if os.path.exists(img_out):
                continue
            try:
                time.sleep(0.25)
                resp = SESSION.get(url, timeout=10)
                if resp.status_code == 429:
                    time.sleep(2.5)
                    resp = SESSION.get(url, timeout=10)
                if resp.status_code != 200:
                    continue
                bgr = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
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

                lens.add_visual_prototype(
                    target_name, bgr, domain=domain, summary=summary, wiki_url=wiki_url, living_status=living_status
                )
                cv2.imwrite(img_out, bgr)
                with open(lbl_out, "w") as f:
                    for xc, yc, bw, bh in norm_boxes:
                        f.write(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                cnt += 1
                added_total += 1
            except Exception:
                continue
        print(f"  + {target_name:<18} total={cnt}/{target_per_class}")

    for sp in ("train", "val", "test"):
        n = len([f for f in os.listdir(os.path.join(ds_dir, "images", sp)) if f.endswith(".jpg")])
        print(f"[ProDataset] {sp}: {n} images")
    print(f"[ProDataset] Newly added web images: {added_total} | CLIP vectors: {len(lens.proto_labels)}")


if __name__ == "__main__":
    main()
