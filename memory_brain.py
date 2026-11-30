"""
Spatial Memory, Mistake Learning & Ollama Brain
=============================================
Gives the robot persistent memory of WHAT it saw, WHERE it saw it,
WHICH WAY it was moving, and WHY it matters:
  - Spatial Memory: remembers last seen zone, distance, motion, and time for every object
  - Episodic Event Log: records danger alerts, newly discovered objects, and departures
  - Mistake Learning: applies user label fixes live and tunes YOLO-World classes
  - Ollama Brain: runs moondream (vision) + qwen3:4b (reasoning) in background,
    plus answers natural-language questions about what the robot saw (/api/ask)
"""

import base64
import json
import os
import threading
import time
import cv2
import requests


DEFAULT_CLASSES = [
    "eyeglasses",
    "cap",
    "watch",
    "pen",
    "headphones",
    "earphones",
    "cable",
    "wallet",
    "keys",
    "trackpad",
    "charger",
    "notebook",
    "glasses case",
]

BASE_ALIASES = {
    "eyeglasses": "spectacles",
    "reading glasses": "spectacles",
    "glasses": "spectacles",
    "baseball cap": "cap",
}

NOISE_AUTO_CLASSES = {
    "object", "missing_object", "none", "n/a", "unknown", "urn", "jeans",
    "wall", "white wall", "ceiling", "floor", "surface", "white surface",
    "shirt", "blue shirt", "t-shirt", "room", "background", "air", "desk",
    "glasses", "spectacles", "reading glasses", "glass", "man", "woman", "people",
}

LOCAL_OLLAMA_URL = "http://localhost:11434"
CLOUD_OLLAMA_URL = "https://ollama.com"
VLM_MODEL = "qwen3-vl:4b"
VISION_MODEL = "moondream"
THINKING_MODEL = "qwen3:4b"
BRAIN_INTERVAL = 35.0


class SpatialMemory:
    """Thread-safe spatial & episodic memory persisted to detection_memory.json."""

    def __init__(self, memory_path: str):
        self.path = memory_path
        self.lock = threading.Lock()
        self._last_event_ts: dict[str, float] = {}
        self.data = {
            "seen_objects": {},
            "corrections": {},
            "custom_classes": list(DEFAULT_CLASSES),
            "vocab_locked": True,
            "events": [],
            "total_frames": 0,
            "total_detections": 0,
        }
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r") as f:
                loaded = json.load(f)
            if isinstance(loaded.get("corrections"), list):
                loaded["corrections"] = {
                    x["wrong"].lower(): x["correct"].lower()
                    for x in loaded["corrections"]
                    if isinstance(x, dict) and x.get("wrong") and x.get("correct")
                }
            with self.lock:
                self.data.update(loaded)
                if not self.data.get("custom_classes"):
                    self.data["custom_classes"] = list(DEFAULT_CLASSES)
                if "vocab_locked" not in self.data:
                    self.data["vocab_locked"] = True
                if "events" not in self.data:
                    self.data["events"] = []
            print(
                f"[Memory] Loaded {len(self.data['seen_objects'])} objects, "
                f"{len(self.data['corrections'])} corrections, "
                f"{len(self.data['custom_classes'])} YOLO classes"
            )
        except Exception as e:
            print(f"[Memory] Load warning: {e}")

    def save(self) -> None:
        with self.lock:
            snap = json.loads(json.dumps(self.data, default=str))
        try:
            with open(self.path, "w") as f:
                json.dump(snap, f, indent=2)
        except Exception as e:
            print(f"[Memory] Save warning: {e}")

    def resolve_label(self, raw_label: str) -> str:
        key = raw_label.lower().strip()
        with self.lock:
            corr = self.data["corrections"].get(key)
        if corr:
            return corr
        return BASE_ALIASES.get(key, raw_label)

    def get_classes(self) -> list[str]:
        with self.lock:
            return list(self.data["custom_classes"])

    def is_vocab_locked(self) -> bool:
        with self.lock:
            return bool(self.data.get("vocab_locked", True))

    def set_vocab_locked(self, locked: bool) -> bool:
        with self.lock:
            self.data["vocab_locked"] = bool(locked)
        self.save()
        return locked

    def add_class(self, class_name: str, from_auto: bool = False) -> tuple[bool, list[str]]:
        name = class_name.strip().lower()
        if not name:
            return False, self.get_classes()
        if from_auto:
            if self.is_vocab_locked():
                return False, self.get_classes()
            if name in NOISE_AUTO_CLASSES or any(
                w in name for w in ("wall", "ceiling", "shirt", "surface", "room", "jeans")
            ):
                return False, self.get_classes()
        with self.lock:
            if name in self.data["custom_classes"]:
                return False, list(self.data["custom_classes"])
            self.data["custom_classes"].append(name)
            updated = list(self.data["custom_classes"])
        self.log_event(f"Tuned detector for '{name}'", key=f"tune:{name}", cooldown=0.0)
        self.save()
        return True, updated

    def add_correction(self, wrong: str, correct: str) -> list[str]:
        w = wrong.strip().lower()
        c = correct.strip().lower()
        with self.lock:
            self.data["corrections"][w] = c
            if c not in self.data["custom_classes"]:
                self.data["custom_classes"].append(c)
            updated = list(self.data["custom_classes"])
        self.log_event(f"Learned correction: '{w}' -> '{c}'", key=f"fix:{w}:{c}", cooldown=0.0)
        self.save()
        return updated

    def log_event(self, message: str, key: str = "", cooldown: float = 5.0) -> None:
        now = time.time()
        with self.lock:
            if key and (now - self._last_event_ts.get(key, 0.0)) < cooldown:
                return
            if key:
                self._last_event_ts[key] = now
            self.data["events"].append({
                "time": time.strftime("%H:%M:%S"),
                "ts": round(now, 2),
                "message": message,
            })
            if len(self.data["events"]) > 35:
                self.data["events"] = self.data["events"][-35:]

    def record_tracked_frame(self, tracked: list[dict], safety: dict, departed: list[dict]) -> None:
        now = time.time()
        now_str = time.strftime("%H:%M:%S")
        should_save = False

        with self.lock:
            self.data["total_frames"] += 1
            self.data["total_detections"] += len(tracked)
            should_save = (self.data["total_frames"] % 150 == 0)

            for d in tracked:
                name = d["label"].lower()
                conf = float(d["confidence"])
                entry = self.data["seen_objects"].get(name)
                if not entry:
                    self.data["seen_objects"][name] = {
                        "count": 1,
                        "first_seen": now_str,
                        "last_seen": now_str,
                        "last_seen_ts": round(now, 2),
                        "avg_confidence": round(conf, 3),
                        "last_zone": d["screen_zone"],
                        "last_closeness": d["closeness"],
                        "last_est_dist": d["est_dist"],
                        "last_motion": d["motion"],
                        "source": "yolo-world",
                    }
                    is_new = True
                else:
                    n = entry["count"] + 1
                    entry["count"] = n
                    entry["last_seen"] = now_str
                    entry["last_seen_ts"] = round(now, 2)
                    entry["avg_confidence"] = round((entry["avg_confidence"] * (n - 1) + conf) / n, 3)
                    entry["last_zone"] = d["screen_zone"]
                    entry["last_closeness"] = d["closeness"]
                    entry["last_est_dist"] = d["est_dist"]
                    entry["last_motion"] = d["motion"]
                    is_new = False

                if is_new:
                    self.data["events"].append({
                        "time": now_str,
                        "ts": round(now, 2),
                        "message": f"Spotted {name} in {d['screen_zone']} ({d['est_dist']})",
                    })

        if safety.get("level") == "DANGER":
            self.log_event(f"⚠️ {safety['headline']}", key="danger_banner", cooldown=4.0)

        for dep in departed:
            self.log_event(
                f"{dep['label']} #{dep['track_id']} left {dep['last_zone']} ({dep['last_motion']})",
                key=f"dep:{dep['label']}",
                cooldown=3.0,
            )

        if should_save:
            self.save()

    def record_vision_objects(self, objects: list[dict]) -> None:
        now = time.time()
        now_str = time.strftime("%H:%M:%S")
        with self.lock:
            for o in objects:
                name = str(o.get("name", "")).strip().lower()
                if not name:
                    continue
                conf = min(max(float(o.get("confidence", 50)) / 100.0, 0.0), 1.0)
                entry = self.data["seen_objects"].get(name)
                if not entry:
                    self.data["seen_objects"][name] = {
                        "count": 1,
                        "first_seen": now_str,
                        "last_seen": now_str,
                        "last_seen_ts": round(now, 2),
                        "avg_confidence": round(conf, 3),
                        "last_zone": "Scene",
                        "last_closeness": 0.0,
                        "last_est_dist": "?",
                        "last_motion": "OBSERVED",
                        "source": "vision-ai",
                    }
                else:
                    n = entry["count"] + 1
                    entry["count"] = n
                    entry["last_seen"] = now_str
                    entry["last_seen_ts"] = round(now, 2)
                    entry["avg_confidence"] = round((entry["avg_confidence"] * (n - 1) + conf) / n, 3)
        self.save()

    def snapshot_for_ui(self) -> dict:
        now = time.time()
        with self.lock:
            items = []
            for k, v in self.data["seen_objects"].items():
                age_s = max(0, int(now - float(v.get("last_seen_ts", now))))
                items.append({
                    "name": k,
                    "count": v.get("count", 1),
                    "avg_confidence": v.get("avg_confidence", 0.5),
                    "last_zone": v.get("last_zone", "Unknown"),
                    "last_est_dist": v.get("last_est_dist", "?"),
                    "last_closeness": v.get("last_closeness", 0),
                    "last_motion": v.get("last_motion", "STILL"),
                    "last_seen": v.get("last_seen", ""),
                    "age_s": age_s,
                    "source": v.get("source", "yolo-world"),
                })
            items.sort(key=lambda x: (x["age_s"] > 5, x["age_s"], -x["count"]))
            return {
                "total_known": len(self.data["seen_objects"]),
                "total_frames": self.data.get("total_frames", 0),
                "objects": items[:20],
                "corrections": dict(self.data.get("corrections", {})),
                "custom_classes": list(self.data.get("custom_classes", [])),
                "vocab_locked": bool(self.data.get("vocab_locked", True)),
                "events": list(reversed(self.data.get("events", [])[-12:])),
            }

    def prompt_context(self) -> str:
        snap = self.snapshot_for_ui()
        lines = []
        if snap["objects"]:
            mem_parts = [
                f"{o['name']} (zone={o['last_zone']}, dist={o['last_est_dist']}, {o['age_s']}s ago)"
                for o in snap["objects"][:10]
            ]
            lines.append("Spatial memory: " + "; ".join(mem_parts))
        if snap["corrections"]:
            corr_parts = [f"{w}->{c}" for w, c in snap["corrections"].items()]
            lines.append("User corrections: " + ", ".join(corr_parts))
        if snap["events"]:
            ev_parts = [f"[{e['time']}] {e['message']}" for e in snap["events"][:5]]
            lines.append("Recent events: " + " | ".join(ev_parts))
        lines.append("Current YOLO-World target classes: " + ", ".join(snap["custom_classes"]))
        return "\n".join(lines)


class OllamaBrain:
    """Background Vision (moondream) + Thinking (qwen3:4b) loop + live Q&A."""

    def __init__(self, memory: SpatialMemory, ollama_api_key: str = "", on_classes_updated=None):
        self.memory = memory
        self.api_key = ollama_api_key
        self.on_classes_updated = on_classes_updated
        self.lock = threading.Lock()
        self.trigger_event = threading.Event()
        self.has_vision = False
        self.has_think = False

        self.state = {
            "vision_text": "Starting up… Vision AI will inspect the scene shortly.",
            "thinking": "",
            "conclusion": "",
            "suggested_classes": [],
            "vision_objects": [],
            "timestamp": "",
            "status": "starting",
            "backend": f"Local Ollama ({VISION_MODEL} + {THINKING_MODEL})",
            "cloud_note": "",
            "duration_s": 0.0,
        }

        self._frame_provider = None
        self._running = False
        self._manual_think = False

    def start(self, frame_provider) -> None:
        """Start background Ollama loop. frame_provider() -> (bgr_frame, tracked_dets, safety)."""
        self._frame_provider = frame_provider
        self._running = True
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._running = False
        self.trigger_event.set()

    def trigger_now(self) -> None:
        self._manual_think = True
        self.trigger_event.set()

    def get_state(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _check_cloud(self) -> str:
        if not self.api_key:
            return "Local Ollama mode"
        try:
            r = requests.post(
                f"{CLOUD_OLLAMA_URL}/api/chat",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                timeout=4,
            )
            if r.status_code == 200:
                return "Ollama Cloud ready"
            if r.status_code == 402:
                return "Ollama Cloud key loaded (needs credits -> Local Ollama active)"
            return f"Ollama Cloud {r.status_code} -> Local Ollama active"
        except Exception:
            return "Local Ollama active"

    def _run(self) -> None:
        cloud_note = self._check_cloud()
        with self.lock:
            self.state["cloud_note"] = cloud_note

        available = []
        for _ in range(10):
            try:
                r = requests.get(f"{LOCAL_OLLAMA_URL}/api/tags", timeout=3)
                if r.status_code == 200:
                    available = [m["name"] for m in r.json().get("models", [])]
                    break
            except Exception:
                pass
            time.sleep(1.5)

        self.has_vlm = False
        self.has_vision = any(VISION_MODEL in m for m in available)
        self.has_think = any(THINKING_MODEL in m for m in available)
        self.has_vlm = any(VLM_MODEL in m for m in available)

        if not self.has_vision and not self.has_vlm:
            with self.lock:
                self.state["status"] = "error"
                self.state["conclusion"] = f"No vision model found in Ollama. Available: {available}"
            return

        def refresh_backend_label():
            with self.lock:
                if self.has_vlm:
                    self.state["backend"] = f"Local Ollama ({VLM_MODEL} Unified Vision+Thinking)"
                else:
                    self.state["backend"] = f"Local Ollama ({VISION_MODEL}" + (f" + {THINKING_MODEL})" if self.has_think else ")")

        with self.lock:
            self.state["status"] = "ready"
        refresh_backend_label()
        print(f"[Brain] Ready: {self.state['backend']} | {cloud_note}")

        cycle_idx = 0
        while self._running:
            wait_s = 2.5 if cycle_idx == 0 else BRAIN_INTERVAL
            self.trigger_event.wait(timeout=wait_s)
            self.trigger_event.clear()
            if not self._running:
                break

            # Auto-upgrade to qwen3-vl:4b as soon as `ollama pull qwen3-vl:4b` completes
            if not self.has_vlm:
                try:
                    tr_tags = requests.get(f"{LOCAL_OLLAMA_URL}/api/tags", timeout=2)
                    if tr_tags.status_code == 200:
                        avail_now = [m["name"] for m in tr_tags.json().get("models", [])]
                        if any(VLM_MODEL in m for m in avail_now):
                            self.has_vlm = True
                            refresh_backend_label()
                            print(f"[Brain] Upgraded live to {VLM_MODEL}!")
                except Exception:
                    pass

            run_think_step = self._manual_think or (cycle_idx % 2 == 0)
            self._manual_think = False
            cycle_idx += 1

            frame, dets, safety = self._frame_provider()
            if frame is None:
                continue

            try:
                with self.lock:
                    self.state["status"] = "analyzing"

                t0 = time.time()
                small = cv2.resize(frame, (640, 480))
                _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64 = base64.b64encode(jpg.tobytes()).decode("utf-8")

                yolo_str = (
                    ", ".join(
                        f"{d['label']}({d['confidence']:.0%}, {d['est_dist']}, {d['motion']})"
                        for d in dets
                    )
                    or "nothing"
                )
                mem_ctx = self.memory.prompt_context()

                vis_raw = ""
                conclusion = ""
                vis_objects = []
                suggested = []

                if self.has_vlm:
                    vlm_prompt = f"""Analyze this live robot camera image accurately.
Live detector saw: {yolo_str}
Safety status: {safety.get('level')} — {safety.get('headline')}
{mem_ctx}

Output ONLY valid JSON:
- "scene": 1 crisp sentence describing what is actually visible (no guessing).
- "reasoning": 1 concise sentence checking safety and noting any concrete item the detector missed (like spectacles, cap, watch, pen, headphones, cable).
- "objects": array of {{"name": "concrete object name", "confidence": integer 1-100}} really visible in the image.
- "add_classes": array of 0-2 concrete portable object nouns clearly visible in the image that are NOT in current target classes ([] if none)."""

                    vr = requests.post(
                        f"{LOCAL_OLLAMA_URL}/api/chat",
                        json={
                            "model": VLM_MODEL,
                            "messages": [{"role": "user", "content": vlm_prompt, "images": [b64]}],
                            "think": False,
                            "stream": False,
                            "keep_alive": "2m",
                            "options": {"num_predict": 550, "temperature": 0.2},
                        },
                        timeout=35,
                    )
                    v_msg = vr.json().get("message", {})
                    content = (v_msg.get("content") or "").strip()
                    thinking_fallback = (v_msg.get("thinking") or "").replace("<think>", "").strip()
                    js, je = content.find("{"), content.rfind("}") + 1
                    if js >= 0 and je > js:
                        try:
                            parsed = json.loads(content[js:je])
                            vis_raw = str(parsed.get("scene") or "").strip()
                            conclusion = str(parsed.get("reasoning") or vis_raw or content[:240]).strip()
                            for o in (parsed.get("objects") or []):
                                if isinstance(o, dict) and o.get("name"):
                                    nm = str(o["name"]).strip().lower()
                                    if nm not in NOISE_AUTO_CLASSES:
                                        vis_objects.append({
                                            "name": BASE_ALIASES.get(nm, nm),
                                            "confidence": int(o.get("confidence", 60)),
                                        })
                            if vis_objects:
                                self.memory.record_vision_objects(vis_objects)
                            for nc in (parsed.get("add_classes") or [])[:2]:
                                added, updated = self.memory.add_class(str(nc), from_auto=True)
                                if added:
                                    suggested.append(str(nc).strip().lower())
                                    if self.on_classes_updated:
                                        self.on_classes_updated(updated)
                        except json.JSONDecodeError:
                            vis_raw = (content or thinking_fallback)[:260]
                            conclusion = vis_raw
                    else:
                        vis_raw = (content or thinking_fallback)[:260]
                        conclusion = vis_raw

                else:
                    vis_prompt = (
                        "Describe everything visible in this photo in plain sentences. "
                        "Name every object, person, and accessory (such as spectacles, eyeglasses, "
                        "watch, keyboard, laptop, phone, cup, bottle, earphones, pen)."
                    )
                    vr = requests.post(
                        f"{LOCAL_OLLAMA_URL}/api/generate",
                        json={
                            "model": VISION_MODEL,
                            "prompt": vis_prompt,
                            "images": [b64],
                            "stream": False,
                            "keep_alive": "10m",
                            "options": {"num_predict": 120, "temperature": 0.2, "repeat_penalty": 1.25},
                        },
                        timeout=25,
                    )
                    vis_raw = vr.json().get("response", "").strip()
                    conclusion = vis_raw[:250]

                    if self.has_think and run_think_step:
                        think_prompt = f"""Robot camera state:
- Safety status: {safety.get('level')} — {safety.get('headline')}
- Live tracked objects: {yolo_str}
- Vision model saw: "{vis_raw}"
{mem_ctx}

Output ONLY valid JSON:
- "reasoning": 1-2 crisp sentences about the scene, any approaching danger, and anything missed.
- "objects": array of {{"name": "concrete object name", "confidence": integer 1-100}} visible in the scene.
- "add_classes": array of 0-2 concrete portable object nouns ([] if none)."""

                        tr = requests.post(
                            f"{LOCAL_OLLAMA_URL}/api/chat",
                            json={
                                "model": THINKING_MODEL,
                                "messages": [{"role": "user", "content": think_prompt}],
                                "think": False,
                                "format": "json",
                                "stream": False,
                                "keep_alive": "10m",
                                "options": {"num_predict": 260, "temperature": 0.2},
                            },
                            timeout=25,
                        )
                        content = (tr.json().get("message", {}).get("content") or "").strip()
                        js, je = content.find("{"), content.rfind("}") + 1
                        if js >= 0 and je > js:
                            try:
                                parsed = json.loads(content[js:je])
                                if parsed.get("reasoning"):
                                    conclusion = str(parsed["reasoning"])
                                for o in (parsed.get("objects") or []):
                                    if isinstance(o, dict) and o.get("name"):
                                        nm = str(o["name"]).strip().lower()
                                        if nm not in NOISE_AUTO_CLASSES:
                                            vis_objects.append({
                                                "name": BASE_ALIASES.get(nm, nm),
                                                "confidence": int(o.get("confidence", 50)),
                                            })
                                if vis_objects:
                                    self.memory.record_vision_objects(vis_objects)
                                for nc in (parsed.get("add_classes") or [])[:2]:
                                    added, updated = self.memory.add_class(str(nc), from_auto=True)
                                    if added:
                                        suggested.append(str(nc).strip().lower())
                                        if self.on_classes_updated:
                                            self.on_classes_updated(updated)
                            except json.JSONDecodeError:
                                if content:
                                    conclusion = content[:250]

                duration = round(time.time() - t0, 1)
                with self.lock:
                    self.state["vision_text"] = vis_raw
                    self.state["thinking"] = f"Vision saw: {vis_raw}"
                    self.state["conclusion"] = conclusion
                    self.state["suggested_classes"] = suggested
                    self.state["vision_objects"] = vis_objects
                    self.state["timestamp"] = time.strftime("%H:%M:%S")
                    self.state["duration_s"] = duration
                    self.state["status"] = "ready"

            except requests.exceptions.Timeout:
                with self.lock:
                    self.state["status"] = "ready"
                    self.state["conclusion"] = "Brain cycle timed out — retrying shortly."
            except Exception as e:
                with self.lock:
                    self.state["status"] = "ready"
                    self.state["conclusion"] = f"Brain error: {str(e)[:180]}"

    def ask_memory(self, question: str) -> str:
        """Answer a natural-language question using live scene + spatial memory."""
        ask_model = THINKING_MODEL if self.has_think else (VLM_MODEL if self.has_vlm else None)
        if not ask_model:
            snap = self.memory.snapshot_for_ui()
            if not snap["objects"]:
                return "I haven't recorded any objects in memory yet."
            top = ", ".join(f"{o['name']} ({o['last_zone']}, {o['age_s']}s ago)" for o in snap["objects"][:5])
            return f"Known objects in memory: {top}"

        _, dets, safety = self._frame_provider()
        live_str = (
            ", ".join(f"{d['label']} #{d['track_id']} at {d['screen_zone']} ({d['est_dist']}, {d['motion']})" for d in dets)
            or "nothing currently visible"
        )
        mem_ctx = self.memory.prompt_context()
        brain_snap = self.get_state()

        prompt = f"""You are the robot's onboard vision & spatial memory assistant.
Answer the user's question directly in 1-2 natural English sentences using ONLY the facts below.
Respond ONLY with JSON in this exact schema (do NOT invent anything not in Facts): {{"reply": "<your 1-2 sentence factual answer based strictly on Facts below>"}}

Facts:
- Safety: {safety.get('level')} — {safety.get('headline')}
- Live now: {live_str}
- Latest scene: {brain_snap.get('vision_text', '')}
{mem_ctx}

Question: {question}"""

        try:
            r = requests.post(
                f"{LOCAL_OLLAMA_URL}/api/chat",
                json={
                    "model": ask_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "think": False,
                    "format": "json",
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {"num_predict": 180, "temperature": 0.2},
                },
                timeout=15,
            )
            content = (r.json().get("message", {}).get("content") or "").strip()
            js, je = content.find("{"), content.rfind("}") + 1
            if js >= 0 and je > js:
                try:
                    parsed = json.loads(content[js:je])
                    val = parsed.get("reply") or parsed.get("answer")
                    if isinstance(val, str) and not val.strip().startswith("{"):
                        return val.strip()
                except json.JSONDecodeError:
                    pass
            return content or "No response."
        except Exception as e:
            return f"Could not query memory: {e}"
