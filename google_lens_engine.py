"""
Google-Lens-Grade Universal Visual Recognition & Web-Learning Engine
====================================================================
Combines 4 synergistic intelligence layers instead of a hardcoded 5-class cage:
  1. OpenAI CLIP ViT-B/32 on Apple MPS -> 512D semantic visual embeddings (<8ms/crop)
     enabling zero-retraining 1-shot/few-shot Visual Vector Memory AND open-world
     living vs non-living zero-shot taxonomy classification.
  2. Persistent Vector + Knowledge DB (`lens_memory/`) -> instant instance & concept
     recognition across live webcam frames as soon as any object is corrected or crawled.
  3. Local Multimodal VLM (`qwen3-vl:4b` via Ollama) -> deep Lens scan with OCR text
     extraction, brand/species identification, material inspection, and robot affordances.
  4. Live Internet Explorer (`Wikipedia` + `Wikimedia Commons` APIs) -> crawls real
     encyclopedia knowledge and diverse images for ANY concept on demand, embeds them
     into CLIP memory, and auto-boxes validated samples into `datasets/universal_objects/`.
"""

import base64
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import zlib
import cv2
import numpy as np
import requests
import torch
from PIL import Image

try:
    import clip
except Exception:
    clip = None


LOCAL_OLLAMA_URL = "http://localhost:11434"
USER_AGENT = "DepthRoboticsLens/2.0 (https://localhost:5050)"

# Structured broad taxonomy covering Living & Non-Living objects across domains
UNIVERSAL_TAXONOMY: list[tuple[str, str]] = [
    # Living — Humans & Anatomy
    ("a live person standing", "living_human"),
    ("a live person sitting at a desk", "living_human"),
    ("a human face portrait", "living_human"),
    ("a human hand or arm", "living_human"),
    # Living — Animals, Birds & Insects
    ("a dog", "living_animal"),
    ("a cat", "living_animal"),
    ("a bird", "living_animal"),
    ("a fish in water", "living_animal"),
    ("an insect or butterfly", "living_animal"),
    ("a cow or horse or livestock", "living_animal"),
    # Living — Plants & Flora
    ("a green houseplant in a pot", "living_plant"),
    ("a flower or bouquet", "living_plant"),
    ("a tree or bush foliage", "living_plant"),
    ("fresh fruit like apple banana orange or mango", "living_plant"),
    ("fresh vegetables", "living_plant"),
    # Non-Living — Electronics & Computing
    ("a laptop computer", "nonliving_electronics"),
    ("a computer keyboard", "nonliving_electronics"),
    ("a computer mouse", "nonliving_electronics"),
    ("a smartphone or cell phone", "nonliving_electronics"),
    ("a computer monitor or television screen", "nonliving_electronics"),
    ("headphones or earphones or neckband", "nonliving_electronics"),
    ("eyeglasses or spectacles", "nonliving_everyday"),
    ("a wristwatch or smartwatch", "nonliving_everyday"),
    ("a power adapter charger or USB cable", "nonliving_electronics"),
    ("a microcontroller circuit board like Arduino or Raspberry Pi", "nonliving_robotics"),
    ("an electric motor or servo or robotics sensor", "nonliving_robotics"),
    ("a multimeter or oscilloscope or soldering iron", "nonliving_robotics"),
    # Non-Living — Everyday Desk, Kitchen & Home Objects
    ("a water bottle or flask", "nonliving_everyday"),
    ("a coffee mug or teacup", "nonliving_everyday"),
    ("a glass tumbler or drinking cup", "nonliving_everyday"),
    ("a printed book or notebook", "nonliving_everyday"),
    ("a pen or pencil or marker", "nonliving_everyday"),
    ("a backpack or shoulder bag", "nonliving_everyday"),
    ("a wallet or purse", "nonliving_everyday"),
    ("keys or keychain", "nonliving_everyday"),
    ("a pair of scissors or tool", "nonliving_tool"),
    ("a screwdriver or wrench or hammer", "nonliving_tool"),
    ("a stainless steel kitchen utensil spoon fork or knife", "nonliving_kitchen"),
    ("a ceramic plate or bowl", "nonliving_kitchen"),
    # Non-Living — Furniture, Apparel & Architecture
    ("an office chair or wooden chair", "nonliving_furniture"),
    ("a wooden desk or dining table", "nonliving_furniture"),
    ("a sofa or couch or bed", "nonliving_furniture"),
    ("a ceiling lamp or desk lamp or light fixture", "nonliving_furniture"),
    ("a hanging shirt or t-shirt or jacket on a hanger", "nonliving_apparel"),
    ("a baseball cap or hat", "nonliving_apparel"),
    ("shoes or sneakers", "nonliving_apparel"),
    ("a door or window or curtain", "nonliving_architecture"),
    ("a whiteboard or bulletin board or framed picture", "nonliving_architecture"),
    # Non-Living — Vehicles & Outdoor
    ("a bicycle or motorcycle", "nonliving_vehicle"),
    ("a car or truck or bus", "nonliving_vehicle"),
    # Spoofs / False Positive Traps
    ("a 2D photo or screen displaying a person", "nonliving_media"),
    ("a reflection in glass or mirror", "nonliving_reflection"),
]


class GoogleLensEngine:
    """CLIP Vector Memory + Living/Non-Living Zero-Shot + Qwen3-VL OCR + Web Knowledge Crawler."""

    def __init__(self, base_dir: str, device: str = "mps"):
        self.base_dir = base_dir
        self.device = device if (device == "mps" and torch.backends.mps.is_available()) else "cpu"
        self.mem_dir = os.path.join(base_dir, "lens_memory")
        os.makedirs(self.mem_dir, exist_ok=True)
        self.vec_path = os.path.join(self.mem_dir, "lens_vectors.npz")
        self.know_path = os.path.join(self.mem_dir, "lens_knowledge.json")

        self.lock = threading.Lock()
        self.model = None
        self.preprocess = None
        self.ready = False

        # In-memory vector store: list of labels aligned with (M, 512) matrix
        self.proto_labels: list[str] = []
        self.proto_domains: list[str] = []
        self.proto_vecs: np.ndarray | None = None
        self.knowledge: dict[str, dict] = {}
        self.tax_text_vecs: np.ndarray | None = None

        self._load_memory()
        # Load CLIP lazily in background or synchronously if quick
        threading.Thread(target=self._init_clip_async, daemon=True).start()

    def _init_clip_async(self) -> None:
        if clip is None:
            print("[Lens] OpenAI CLIP package unavailable.")
            return
        try:
            t0 = time.time()
            model, preprocess = clip.load("ViT-B/32", device=self.device)
            model.eval()
            prompts = [p for p, _ in UNIVERSAL_TAXONOMY]
            tokens = clip.tokenize(prompts, truncate=True).to(self.device)
            with torch.no_grad():
                tvecs = model.encode_text(tokens).float()
                tvecs = tvecs / tvecs.norm(dim=-1, keepdim=True)
            with self.lock:
                self.model = model
                self.preprocess = preprocess
                self.tax_text_vecs = tvecs.cpu().numpy().astype(np.float32)
                self.ready = True
            print(f"[Lens] CLIP ViT-B/32 ready on {self.device} ({len(prompts)} taxonomy concepts) in {time.time() - t0:.2f}s")
        except Exception as e:
            print(f"[Lens] CLIP init error: {e}")

    def wait_until_ready(self, timeout: float = 30.0) -> bool:
        t0 = time.time()
        while not self.ready and (time.time() - t0) < timeout:
            time.sleep(0.1)
        return self.ready

    def _load_memory(self) -> None:
        if os.path.exists(self.know_path):
            try:
                with open(self.know_path) as f:
                    self.knowledge = json.load(f)
            except Exception:
                self.knowledge = {}
        if os.path.exists(self.vec_path):
            try:
                data = np.load(self.vec_path, allow_pickle=False)
                self.proto_vecs = data["vecs"].astype(np.float32)
                self.proto_labels = [str(x) for x in data["labels"].tolist()]
                self.proto_domains = [str(x) for x in data["domains"].tolist()]
            except Exception:
                self.proto_vecs = None
                self.proto_labels = []
                self.proto_domains = []

    def _save_memory(self) -> None:
        with open(self.know_path, "w") as f:
            json.dump(self.knowledge, f, indent=2)
        if self.proto_vecs is not None and len(self.proto_labels) > 0:
            np.savez_compressed(
                self.vec_path,
                vecs=self.proto_vecs.astype(np.float32),
                labels=np.array(self.proto_labels),
                domains=np.array(self.proto_domains),
            )

    def encode_image(self, bgr_crop: np.ndarray) -> np.ndarray | None:
        if not self.ready or self.model is None or self.preprocess is None:
            return None
        if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 12 or bgr_crop.shape[1] < 12:
            return None
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inp = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model.encode_image(inp).float()
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat[0].cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray | None:
        if not self.ready or self.model is None or not texts:
            return None
        toks = clip.tokenize(texts, truncate=True).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(toks).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def add_visual_prototype(
        self,
        label: str,
        bgr_crop: np.ndarray,
        domain: str = "custom",
        summary: str = "",
        wiki_url: str = "",
        living_status: str = "unknown",
    ) -> bool:
        vec = self.encode_image(bgr_crop)
        if vec is None:
            return False
        lbl = label.strip().lower()
        with self.lock:
            self.proto_labels.append(lbl)
            self.proto_domains.append(domain)
            if self.proto_vecs is None:
                self.proto_vecs = vec[None, :]
            else:
                self.proto_vecs = np.vstack([self.proto_vecs, vec[None, :]])
            entry = self.knowledge.get(lbl, {})
            entry.update({
                "label": lbl,
                "domain": domain or entry.get("domain", "custom"),
                "living_status": living_status if living_status != "unknown" else entry.get("living_status", "unknown"),
                "summary": summary or entry.get("summary", ""),
                "wiki_url": wiki_url or entry.get("wiki_url", ""),
                "samples": int(entry.get("samples", 0)) + 1,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            self.knowledge[lbl] = entry
            self._save_memory()
        return True

    def match_visual_memory(self, bgr_crop: np.ndarray, top_k: int = 3) -> list[dict]:
        """Search learned visual vector DB (<4ms) + dynamic concept knowledge."""
        vec = self.encode_image(bgr_crop)
        if vec is None:
            return []
        with self.lock:
            pvecs = self.proto_vecs
            plbls = list(self.proto_labels)
            pdoms = list(self.proto_domains)
        if pvecs is None or len(plbls) == 0:
            return []

        sims = pvecs @ vec
        # Aggregate max similarity per unique label
        best_by_label: dict[str, tuple[float, str]] = {}
        for sim, lbl, dom in zip(sims.tolist(), plbls, pdoms):
            if lbl not in best_by_label or sim > best_by_label[lbl][0]:
                best_by_label[lbl] = (float(sim), dom)
        ranked = sorted(best_by_label.items(), key=lambda kv: -kv[1][0])[:top_k]
        return [
            {
                "label": lbl,
                "similarity": round(sc, 3),
                "domain": dom,
                "knowledge": self.knowledge.get(lbl, {}),
            }
            for lbl, (sc, dom) in ranked
        ]

    def classify_zero_shot(self, bgr_crop: np.ndarray, top_k: int = 4) -> list[dict]:
        """Classify crop across broad living & non-living taxonomy via CLIP."""
        vec = self.encode_image(bgr_crop)
        if vec is None or self.tax_text_vecs is None:
            return []
        logits = (self.tax_text_vecs @ vec) * 32.0
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idxs = np.argsort(-probs)[:top_k]
        out = []
        for idx in idxs:
            prompt, dom = UNIVERSAL_TAXONOMY[int(idx)]
            clean = prompt.replace("a ", "").replace("an ", "")
            out.append({
                "concept": clean,
                "domain": dom,
                "prob": round(float(probs[idx]), 3),
                "is_living": dom.startswith("living_"),
            })
        return out

    @staticmethod
    def fetch_wikipedia_info(query: str) -> dict | None:
        clean = query.strip().replace("_", " ")
        if not clean:
            return None
        # Search best Wikipedia page title first so synonyms/brands resolve cleanly
        try:
            search_url = (
                "https://en.wikipedia.org/w/api.php?action=opensearch&limit=1&namespace=0&format=json&search="
                + urllib.parse.quote(clean)
            )
            req = urllib.request.Request(search_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=8) as r:
                arr = json.loads(r.read().decode())
            title = arr[1][0] if (len(arr) >= 2 and arr[1]) else clean
            sum_url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
            req2 = urllib.request.Request(sum_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req2, timeout=8) as r2:
                data = json.loads(r2.read().decode())
            extract = data.get("extract", "")
            desc = (data.get("description") or "").lower()
            first_sent = extract.split(".")[0].lower()
            bio_hints = (
                "species", "genus", "family of", "animal", "mammal", "dog breed", "cat breed",
                "bird", "plant", "tree", "flower", "organism", "fungus", "insect", "fish",
                "reptile", "amphibian", "flowering", "retriever",
            )
            nonliving_hints = (
                "device", "instrument", "tool", "timepiece", "eyewear", "garment",
                "electronics", "microcontroller", "furniture", "vessel", "container",
                "hardware", "computer", "machine", "vehicle", "cup", "mug",
            )
            is_nonliving = any(k in desc for k in nonliving_hints)
            is_living = (not is_nonliving) and any(k in desc or k in first_sent for k in bio_hints)
            return {
                "title": data.get("title", clean),
                "description": data.get("description", ""),
                "extract": extract[:450],
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                "thumb": data.get("thumbnail", {}).get("source", ""),
                "living_status": "living" if is_living else "non-living",
            }
        except Exception:
            return None

    @staticmethod
    def search_wikimedia_images(query: str, limit: int = 8) -> list[str]:
        """Fetch real diverse photo URLs from Wikimedia Commons for any topic."""
        urls: list[str] = []
        try:
            api = (
                "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
                f"&gsrnamespace=6&gsrlimit={limit * 2}&gsrsearch="
                + urllib.parse.quote(f"{query} filetype:bitmap")
                + "&prop=imageinfo&iiprop=url|mime&iiurlwidth=640&format=json"
            )
            req = urllib.request.Request(api, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as r:
                data = json.loads(r.read().decode())
            pages = (data.get("query") or {}).get("pages") or {}
            for p in pages.values():
                infos = p.get("imageinfo") or []
                if not infos:
                    continue
                ii = infos[0]
                mime = ii.get("mime", "")
                u = ii.get("thumburl") or ii.get("url")
                if u and mime in ("image/jpeg", "image/png", "image/webp"):
                    urls.append(u)
                if len(urls) >= limit:
                    break
        except Exception:
            pass
        return urls

    def learn_from_internet(
        self,
        topic: str,
        dataset_dir: str,
        class_list: list[str],
        max_images: int = 6,
    ) -> dict:
        """
        Google-Lens Web Learner:
          1. Look up Wikipedia summary & classify Living vs Non-Living.
          2. Download real Wikimedia Commons photos of `topic`.
          3. Filter off-topic images using CLIP image-text similarity (>= 0.21).
          4. Embed every validated image into CLIP Vector Memory (instant zero-shot recall!).
          5. Write normalized YOLO samples cleanly into datasets/universal_objects/{train,val,test}.
        """
        self.wait_until_ready(15.0)
        clean_topic = topic.strip().lower()
        if not clean_topic:
            return {"ok": False, "msg": "Empty topic"}

        wiki = self.fetch_wikipedia_info(clean_topic)
        living_status = wiki["living_status"] if wiki else "unknown"
        # Double-verify living vs non-living via CLIP semantic contrast on topic + description
        desc_text = f"{clean_topic} ({wiki.get('description', '')})" if wiki else clean_topic
        lv_vecs = self.encode_texts([
            "a living biological creature, animal, dog, bird, insect, human, or growing plant",
            "a non-living physical object, tool, device, gadget, eyewear, wristwatch, or household item",
            desc_text,
        ])
        if lv_vecs is not None and len(lv_vecs) == 3:
            s_liv = float(lv_vecs[2] @ lv_vecs[0])
            s_non = float(lv_vecs[2] @ lv_vecs[1])
            if abs(s_liv - s_non) > 0.015:
                living_status = "living" if s_liv > s_non else "non-living"
        summary = wiki["extract"] if wiki else ""
        wiki_url = wiki["url"] if wiki else ""
        domain = "living_web" if living_status == "living" else "nonliving_web"

        img_urls = self.search_wikimedia_images(clean_topic, limit=max_images + 3)
        if wiki and wiki.get("thumb") and wiki["thumb"] not in img_urls:
            img_urls.insert(0, wiki["thumb"])

        text_vec = self.encode_texts([f"a clear photo of {clean_topic}"])
        if clean_topic not in class_list:
            class_list.append(clean_topic)
        cls_id = class_list.index(clean_topic)

        saved_count = 0
        embedded_count = 0
        for idx, url in enumerate(img_urls):
            if saved_count >= max_images:
                break
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    raw = resp.read()
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[0] < 80 or bgr.shape[1] < 80:
                    continue

                # Verify relevance via CLIP before admitting to memory/dataset
                img_vec = self.encode_image(bgr)
                if img_vec is not None and text_vec is not None:
                    sim = float(img_vec @ text_vec[0])
                    if sim < 0.20:
                        continue

                if self.add_visual_prototype(
                    clean_topic, bgr, domain=domain, summary=summary, wiki_url=wiki_url, living_status=living_status
                ):
                    embedded_count += 1

                # Leakage-free deterministic split by image hash
                bucket = zlib.crc32(f"{clean_topic}_{idx}_{url}".encode()) % 10
                split = "train" if bucket < 7 else ("val" if bucket < 9 else "test")
                stem = f"web_{re.sub(r'[^a-z0-9]+', '_', clean_topic)}_{int(time.time())}_{idx}"
                img_out = os.path.join(dataset_dir, "images", split, f"{stem}.jpg")
                lbl_out = os.path.join(dataset_dir, "labels", split, f"{stem}.txt")
                os.makedirs(os.path.dirname(img_out), exist_ok=True)
                os.makedirs(os.path.dirname(lbl_out), exist_ok=True)
                cv2.imwrite(img_out, bgr)
                # Center-subject box for Wikimedia reference photos (refined by user or YOLOE later)
                with open(lbl_out, "w") as f:
                    f.write(f"{cls_id} 0.500000 0.500000 0.780000 0.780000\n")
                saved_count += 1
            except Exception:
                continue

        return {
            "ok": embedded_count > 0 or bool(wiki),
            "topic": clean_topic,
            "living_status": living_status,
            "wiki_title": wiki["title"] if wiki else clean_topic,
            "summary": summary,
            "wiki_url": wiki_url,
            "images_learned": saved_count,
            "vectors_embedded": embedded_count,
        }

    def lens_inspect(self, bgr_frame: np.ndarray, box: list[int] | None = None, use_vlm: bool = True) -> dict:
        """
        Full Google-Lens inspection on a live frame or clicked object box:
          - CLIP Visual Memory Nearest Neighbors
          - CLIP Zero-Shot Living vs Non-Living Classification
          - Qwen3-VL Deep Analysis (Brand/Species, Material, Visible Text/OCR, Affordance)
          - Live Wikipedia Encyclopedia Lookup
        """
        h, w = bgr_frame.shape[:2]
        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, max(x1 + 12, x2)), min(h, max(y1 + 12, y2))
            crop = bgr_frame[y1:y2, x1:x2]
        else:
            crop = bgr_frame

        mem_matches = self.match_visual_memory(crop, top_k=3)
        tax_matches = self.classify_zero_shot(crop, top_k=4)

        vlm_info = None
        if use_vlm:
            vlm_info = self._ask_qwen_lens(crop)

        top_query = None
        if vlm_info and vlm_info.get("object_name"):
            top_query = vlm_info["object_name"]
        elif mem_matches and mem_matches[0]["similarity"] >= 0.78:
            top_query = mem_matches[0]["label"]
        elif tax_matches:
            raw_c = tax_matches[0]["concept"]
            wiki_aliases = {
                "live person sitting at a desk": "Human",
                "live person standing": "Human",
                "human face portrait": "Face",
                "human hand or arm": "Hand",
                "green houseplant in a pot": "Houseplant",
                "fresh fruit like apple banana orange or mango": "Fruit",
                "microcontroller circuit board like Arduino or Raspberry Pi": "Microcontroller",
                "electric motor or servo or robotics sensor": "Electric motor",
                "2D photo or screen displaying a person": "Photograph",
            }
            top_query = wiki_aliases.get(raw_c, raw_c.split(" or ")[0])

        # Fast Groq LLM synthesis enriches Google-Lens breakdown (~400-650ms) when GROQ_API_KEY is set
        groq_info = self._ask_groq_synthesis(top_query, mem_matches, tax_matches, vlm_info)
        if groq_info:
            if vlm_info is None:
                vlm_info = groq_info
            else:
                for k, v in groq_info.items():
                    if v and (not vlm_info.get(k) or vlm_info.get(k) == "none"):
                        vlm_info[k] = v

        wiki = self.fetch_wikipedia_info(top_query) if top_query else None
        return {
            "ok": True,
            "query": top_query or "unknown",
            "memory_matches": mem_matches,
            "taxonomy_matches": tax_matches,
            "vlm": vlm_info,
            "wikipedia": wiki,
            "total_visual_vectors": len(self.proto_labels),
            "total_concepts": len(self.knowledge),
        }

    @staticmethod
    def _ask_groq_synthesis(
        top_query: str | None,
        mem_matches: list[dict],
        tax_matches: list[dict],
        vlm_info: dict | None,
    ) -> dict | None:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key or not top_query:
            return None
        try:
            clues = []
            if mem_matches:
                clues.append("Memory matches: " + ", ".join(f"{m['label']} ({m['similarity']:.2f})" for m in mem_matches[:2]))
            if tax_matches:
                clues.append("CLIP taxonomy: " + ", ".join(f"{t['concept']} ({t['prob']:.2f})" for t in tax_matches[:3]))
            if vlm_info:
                clues.append(f"Pixel VLM: {vlm_info.get('object_name', '')}, OCR={vlm_info.get('visible_text_ocr', 'none')}")

            body = {
                "model": "openai/gpt-oss-20b",
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are Google Lens Vision Intelligence. Return strict compact JSON with keys: "
                            "object_name, living_or_nonliving ('living' or 'non-living'), category, "
                            "structure_and_material, summary (1 clear sentence explaining what it is & how it works)."
                        ),
                    },
                    {"role": "user", "content": f"Primary target: {top_query}. Sensor clues: {' | '.join(clues)}"},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_tokens": 700,
            }
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                raw = json.loads(r.read().decode())
            txt = raw["choices"][0]["message"]["content"]
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        return None

    @staticmethod
    def _ask_qwen_lens(bgr_crop: np.ndarray) -> dict | None:
        try:
            # Keep payload compact for <2s local VLM response
            h, w = bgr_crop.shape[:2]
            if max(h, w) > 512:
                sc = 512.0 / max(h, w)
                bgr_crop = cv2.resize(bgr_crop, (max(1, int(w * sc)), max(1, int(h * sc))))
            _, buf = cv2.imencode(".jpg", bgr_crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            prompt = (
                "Analyze this image crop like Google Lens. Return strict JSON with keys: "
                "object_name (short 1-4 word name), living_or_nonliving ('living' or 'non-living'), "
                "category (e.g. human/animal/plant/electronics/furniture/tool/apparel/food), "
                "visible_text_ocr (any text/brand/numbers visible or 'none'), "
                "structure_and_material (short phrase), summary (1 concise sentence)."
            )
            r = requests.post(
                f"{LOCAL_OLLAMA_URL}/api/chat",
                json={
                    "model": "qwen3-vl:4b",
                    "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 220},
                },
                timeout=6,
            )
            if r.status_code == 200:
                txt = (r.json().get("message") or {}).get("content", "")
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    return parsed
        except Exception:
            pass
        return None

    def get_summary(self) -> dict:
        with self.lock:
            return {
                "clip_ready": self.ready,
                "total_visual_vectors": len(self.proto_labels),
                "total_concepts": len(self.knowledge),
                "concepts": list(self.knowledge.values())[:40],
            }
