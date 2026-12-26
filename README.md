# 🏗️ SafeSite AI

> **Field-Deployable AI Safety Monitoring for Small-Scale Construction Sites**  
> Real-Time Helmet Compliance Kiosk with Multilingual Voice Feedback, Local SQLite Audit Logging, and Separate Experimental Vest Module.

---

## 📌 Overview
Over 85% of construction activity in developing regions like India is managed by small contractors and local builders with tight budgets and diverse, non-literate workforces. **SafeSite AI** is an offline, CPU-only computer vision kiosk designed to run on standard laptop hardware using a single USB webcam.

Instead of complex cloud dashboards, SafeSite AI communicates directly with workers at the entry gate using:
- 🔊 **Sequential Regional Voice Prompts:** Hindi ➔ Bhojpuri ➔ Maithili (browser-played HTML5 audio from pre-generated `gTTS` MP3s, with mute toggle)
- 🪧 **Visual Onboarding Pamphlet Mode:** High-contrast iconography directing non-compliant workers to Spare PPE Bin A
- 📦 **Zero-Wasted-Day Recovery Loop:** Workers equip spare gear from Bin A and hit `Re-Scan` in under a minute
- 💾 **Local SQLite Persistence (`safesite.db`):** Compliance counts, audit logs, and manual override flags survive server restarts
- 📄 **Contractor Safety Audit Reports:** One-click printable PDF report + copy-ready WhatsApp daily summary

> **⚠️ Active Pipeline vs. Separate Vest Module**  
> The **current active working gate pipeline** (`vision_engine.py`) enforces **Safety Helmet compliance** (`helmet` vs. `no_helmet`). **Reflective Safety Vest detection is NOT integrated into the active working gate decision** and is maintained separately as a standalone experimental module (`experimental/vest_module.py`, along with `prepare_vest_dataset.py`, `train_vest_model.py`, `collect_vest_dataset.py`, and `safesite_vest_yolov8n.onnx`) pending collection of real-world vest imagery.

---

## ⚡ Quick Start (Run in 3 Steps)

Run SafeSite AI on any standard laptop CPU without a GPU:

```bash
# 1. Clone the repository
git clone https://github.com/Shivansh-20/safesite.git
cd safesite

# 2. Install requirements
pip install -r requirements.txt

# 3. Start the kiosk server
python server.py
```

Open your browser and visit:  
👉 **`http://localhost:8000`**

---

## 🧠 Active Vision Architecture & Separate Experimental Module

### 1. Active Working Pipeline — Helmet Compliance (`vision_engine.py`)
- **Model:** `safesite_yolov8n.onnx` (12.09 MB, `416×416` input, classes: `0: helmet`, `1: no_helmet`)
- **Inference Runtime:** **ONNX Runtime CPU** (`CPUExecutionProvider`, ~17.5 ms/frame ≈ 57 FPS) with automatic fallback to **OpenCV DNN** (~29 ms/frame) and **OpenCV HSV/specular heuristic** if ONNX is unavailable.
- **Confidence Threshold:** Tuned to `0.55` (NMS IoU `0.45`) to suppress background clutter false positives while preserving helmet/no-helmet recall.
- **Primary Worker Attention Filter:** Ranks detected heads by bounding-box area, horizontal centrality, and vertical depth (`rank_head()`) so background passersby in the queue cannot alter the foreground entrant's gate decision.
- **Temporal Stabilization FSM:** `2.0 s` hold timer with `0.45 s` flicker-debounce grace window absorbs brief voltage dips or head tilts before locking the scan and logging to SQLite.
- **True Hardware Release on Halt (`H` key):** Calls `cap.release()` to extinguish the webcam LED and pauses active uptime tracking.

### 2. Separate Experimental Module — Safety Vest (`experimental/vest_module.py`)
- **Status:** **Not implemented in the active working gate-clearance pipeline** (kept isolated for independent development and testing).
- **Components:** `experimental/vest_module.py` (`ExperimentalVestDetector` supporting `416×416` ONNX YOLO parsing + EN ISO 20471 fluorescent lime/orange & silver-strip HSV detection), `collect_vest_dataset.py`, `prepare_vest_dataset.py`, `train_vest_model.py`, and `safesite_vest_yolov8n.onnx`.
- **Why Separated:** `dataset/raw/vest/` currently contains `0` real captured vest photos; the vest module will be integrated into the active gate decision only after real multi-lighting vest imagery is collected and independently validated.

---

## ⌨️ Operator Keyboard Shortcuts (Stealth Controls)

| Key | Alternative | Action | Use Case |
| :---: | :---: | :--- | :--- |
| **`C`** | **`2`** | **Force Clear (Manual Override)** | Clears visitors, inspectors, or exempt personnel. Logged in SQLite with `is_override = 1`. |
| **`M`** | **`1`** | **Force Missing (Manual Override)** | Flags missing safety gear, opens onboarding pamphlet, and triggers 3-language audio alert. |
| **`R`** | — | **Re-Scan Current Worker** | Unlocks the scanner to re-evaluate the worker after equipping spare gear from Bin A. |
| **`N`** | — | **Next Worker** | Increments the worker ID counter and resets the gate for the next person in line. |
| **`H`** | — | **Halt / Resume** | Pauses the kiosk, pauses active uptime, and physically releases webcam hardware. |
| **`[`** / **`]`** | — | **Capture Helmet / No-Helmet** | Saves raw webcam frames to `dataset/raw/helmet/` or `dataset/raw/no_helmet/`. |
| **`{`** / **`}`** | — | **Capture Vest / No-Vest** | Saves raw webcam frames to `dataset/raw/vest/` or `dataset/raw/no_vest/` (for experimental vest training). |
| **`\`** | — | **Capture Background** | Saves empty-scene hard-negative frames to `dataset/raw/background/`. |

---

## 📂 Project Structure
```
safesite/
├── server.py                        # FastAPI server, MJPEG streamer, WhatsApp summary & PDF report
├── vision_engine.py                 # Active helmet YOLOv8n ONNX pipeline, Primary Worker Filter & 2s/0.45s FSM
├── database.py                      # Local SQLite persistence (safesite.db) with manual override tagging
├── audio_engine.py                  # Multilingual gTTS MP3 generator (Hindi, Bhojpuri, Maithili)
├── safesite_yolov8n.onnx            # Active 12.09 MB YOLOv8n Helmet ONNX model (416x416)
├── experimental/
│   └── vest_module.py               # Standalone experimental Safety Vest detector (SEPARATED from active pipeline)
├── safesite_vest_yolov8n.onnx       # Experimental vest ONNX artifact (not active in gate clearance)
├── collect_dataset.py               # Webcam snapshot collector for helmet/no_helmet/background
├── prepare_dataset.py               # Helmet auto-annotator & multi-domain synthetic augmentation
├── train_yolo.py                    # Helmet YOLOv8n trainer & ONNX exporter
├── collect_vest_dataset.py          # Experimental vest snapshot collector
├── prepare_vest_dataset.py          # Experimental vest auto-annotator & synthesizer
├── train_vest_model.py              # Experimental vest YOLOv8n trainer & ONNX exporter
├── test_construction_simulation.py  # 6-scenario automated construction site stress test suite
├── requirements.txt                 # Python dependencies
├── SafeSite_AI_Research_Paper.docx  # University research paper (DOCX)
├── SafeSite_AI_Research_Paper.pdf   # University research paper (PDF)
└── static/
    ├── index.html                   # Kiosk dashboard, visual pamphlet & contractor panel
    ├── css/style.css                # Dark glassmorphism styling
    ├── js/app.js                    # Polling controller, HTML5 sequential audio player & hotkeys
    └── audio/                       # Pre-synthesized Hindi, Bhojpuri & Maithili MP3 prompts
```
