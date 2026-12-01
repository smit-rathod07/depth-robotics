"""
Bootstrap Diverse Everyday-Objects Dataset from Official COCO Splits (Leakage-Free)
=================================================================================
Downloads official Ultralytics `coco2017labels.zip`, selects a balanced multi-condition
cohort across the 5 target classes + hard negatives (living & non-living scenes):
  - `train/` (70%): sampled strictly from COCO `train2017`
  - `val/`   (20%): sampled strictly from COCO `val2017`
  - `test/`  (10%): held-out unseen subset of COCO `val2017`
"""

import concurrent.futures
import json
import os
import random
import time
import urllib.request
import zipfile

COCO_TO_EVERYDAY = {
    66: 0,  # keyboard
    64: 1,  # mouse
    39: 2,  # bottle
    63: 3,  # laptop
    67: 4,  # cell phone
}
EVERYDAY_NAMES = ["keyboard", "mouse", "bottle", "laptop", "cell phone"]


def download_file(url: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve(url, dst)


def select_balanced_samples(label_dir: str, per_class_cap: int, neg_cap: int, seed: int = 42):
    rng = random.Random(seed)
    by_class = {c: [] for c in range(5)}
    negatives = []

    files = sorted(f for f in os.listdir(label_dir) if f.endswith(".txt"))
    rng.shuffle(files)

    for fn in files:
        lp = os.path.join(label_dir, fn)
        with open(lp) as f:
            lines = [ln.strip().split() for ln in f if ln.strip()]
        mapped = []
        present = set()
        for parts in lines:
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if cid in COCO_TO_EVERYDAY:
                ev = COCO_TO_EVERYDAY[cid]
                mapped.append(f"{ev} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                present.add(ev)
        if present:
            for c in present:
                if len(by_class[c]) < per_class_cap:
                    by_class[c].append((fn, mapped))
        elif len(negatives) < neg_cap:
            negatives.append((fn, []))

        if all(len(v) >= per_class_cap for v in by_class.values()) and len(negatives) >= neg_cap:
            break

    chosen = {}
    for c in range(5):
        for fn, mapped in by_class[c]:
            chosen[fn] = mapped
    for fn, mapped in negatives:
        chosen.setdefault(fn, mapped)
    return list(chosen.items())


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ds_dir = os.path.join(base_dir, "datasets", "everyday_objects")
    cache_dir = os.path.join(base_dir, "datasets", "_cache")
    os.makedirs(cache_dir, exist_ok=True)

    labels_zip = os.path.join(cache_dir, "coco2017labels.zip")
    print("[Bootstrap] Downloading coco2017labels.zip...")
    download_file("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip", labels_zip)

    coco_labels_root = os.path.join(cache_dir, "coco", "labels")
    if not os.path.exists(os.path.join(coco_labels_root, "val2017")):
        print("[Bootstrap] Extracting COCO labels...")
        with zipfile.ZipFile(labels_zip, "r") as zf:
            zf.extractall(cache_dir)

    train_items = select_balanced_samples(os.path.join(coco_labels_root, "train2017"), per_class_cap=52, neg_cap=45, seed=101)
    val_pool = select_balanced_samples(os.path.join(coco_labels_root, "val2017"), per_class_cap=22, neg_cap=18, seed=202)
    random.Random(202).shuffle(val_pool)

    # Split val_pool strictly 2:1 into val/ (20%) and held-out unseen test/ (10%)
    n_test = max(25, len(val_pool) // 3)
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
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)
        for fn, mapped_lines in items:
            stem = os.path.splitext(fn)[0]
            img_name = f"{stem}.jpg"
            url = f"http://images.cocodataset.org/{coco_split}/{img_name}"
            jobs.append((url, os.path.join(img_out, img_name), os.path.join(lbl_out, f"{stem}.txt"), mapped_lines))

    print(f"[Bootstrap] Downloading {len(jobs)} diverse images (train={len(train_items)}, val={len(val_items)}, test={len(test_items)})...")

    def worker(job):
        url, dst_img, dst_lbl, mapped_lines = job
        try:
            download_file(url, dst_img)
            with open(dst_lbl, "w") as f:
                f.write("\n".join(mapped_lines) + ("\n" if mapped_lines else ""))
            return True
        except Exception:
            return False

    t0 = time.time()
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for ok in ex.map(worker, jobs):
            if ok:
                ok_cnt += 1

    print(f"[Bootstrap] Downloaded {ok_cnt}/{len(jobs)} images in {time.time() - t0:.1f}s!")

    # Summarize counts
    for sp in ("train", "val", "test"):
        n_i = len([f for f in os.listdir(os.path.join(ds_dir, "images", sp)) if f.endswith(".jpg")])
        print(f"  {sp}: {n_i} images")


if __name__ == "__main__":
    main()
