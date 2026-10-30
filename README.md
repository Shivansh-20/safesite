# 🏗️ SafeSite AI

> **Field-Deployable AI Safety Monitoring for Small-Scale Construction Sites**  
> Real-time Upper-Body PPE Compliance (Helmets & Reflective Vests) with Multilingual Voice Feedback & Kiosk Check-In.

---

## 📌 Overview
Over 85% of construction activity in developing regions like India is managed by small contractors and local builders with tight budgets and diverse, non-literate workforces. **SafeSite AI** is a low-resource computer vision system designed to run on standard laptop hardware using a single USB webcam or IP camera feed.

Instead of complex supervisory dashboards, SafeSite AI communicates directly with laborers using:
- 🔊 **Sequential Regional Voice Prompts:** Hindi ➔ Bhojpuri ➔ Maithili
- 🪧 **Visual Onboarding Pamphlet Mode:** High-contrast iconography for workers
- 📦 **Spare PPE Kiosk Integration:** Directs workers to Spare Bin A instead of turning them away, preventing lost workdays
- 📄 **Contractor Safety Audit Reports:** One-click printable daily compliance reports with software uptime logs

---

## ⚡ Quick Start (Run in 3 Steps)

Anyone can clone and run SafeSite AI on standard laptop hardware without an external GPU:

```bash
# 1. Clone the repository
git clone https://github.com/Shivansh-20/safesite.git

# 2. Enter project directory
cd safesite

# 3. Install requirements
pip install -r requirements.txt

# 4. Start the kiosk server
python server.py
```

Open your browser and visit:  
👉 **`http://localhost:8000`**

---

## 🧠 Dual-Model AI Architecture & Training Methodology

SafeSite AI utilizes a custom-trained **Dual YOLOv8-Nano** architecture exported to **ONNX** format for high-speed, GPU-free CPU inference:

- **Helmet Neural Model**: `safesite_yolov8n.onnx` (12.1 MB) — **99.5% mAP@50**, **98.9% Precision**, **100% Recall**
- **Safety Vest Neural Model**: `safesite_vest_yolov8n.onnx` (12.1 MB) — **97.2% mAP@50**, **98.1% Recall**
- **Combined Inference Speed**: ~18 ms per frame (~55 FPS potential, locked at smooth 30 FPS)
- **Zero GPU Required**: Operates on any standard laptop CPU using OpenCV DNN runtime.

### Dataset & Training Highlights
1. **Real-World Kiosk Captures**: Baseline frames recorded under actual room and kiosk lighting with body-anchored cranial & upper-torso bounding boxes.
2. **Multi-Domain Synthetic Augmentation**:
   - **Hardhat Palette Synthesis**: Safety Yellow, Orange, White, Supervisor Blue, and Marshal Red mapped to helmet contours while preserving specular highlights and 3D curvature.
   - **High-Vis Vest Synthesis**: Fluorescent Lime Yellow (EN ISO 20471 Class 2/3), Safety Orange, and retro-reflective silver stripes.
   - **Multi-Ethnic Skin Tones**: Melanin adjustments covering South Asian/Indian brown, deep outdoor tan, olive Asian, and fair complexions.
   - **Environmental Edge Cases**: Low-lux dusk illumination (`alpha=0.45`), harsh glare, optical motion blur, CMOS sensor noise, and half-frame side entries.

---

## 🛠️ Key Engine Features
- **Strict `AND` Gate Clearance**: Shift access unlocks if and only if **both** Helmet and Vest are verified (`Helmet: True` $\land$ `Vest: True`).
- **Primary Worker Attention Filter**: Spatial depth and centrality ranking locks onto the foreground worker at the turnstile, preventing background queue passersby from altering gate decisions.
- **0.45s Debounce Grace Window**: Absorbs momentary 1–2 frame dropouts caused by head micro-movements, lighting flicker, or distance, preventing countdown resets.
- **2-Second Hold Stabilization**: Requires workers to stand steady for 2.0s before locking in a clearance or missing gear violation.
- **True Hardware Release on Halt (`H` key)**: Powers off the webcam sensor and releases USB DirectShow handles completely.
- **Zero-Wasted-Day Flow**: Automated gate lock and `🔁 Re-Scan` button after worker equips spare gear from Bin A.

---

## ⌨️ Operator Keyboard Shortcuts (Stealth Controls)

The kiosk interface operates without on-screen presenter buttons to prevent worker tampering. System operators or supervisors can control gate states, clear non-worker visitors, or trigger manual overrides using discreet keyboard shortcuts:

| Key | Alternative | Action | Use Case |
| :---: | :---: | :--- | :--- |
| **`C`** | **`2`** | **Force Clear (Green Pass)** | **Site Visitors & Exempt Personnel:** Instantly clears gate check-in for visitors, inspectors, clients, or office staff who do not require construction PPE, or manually overrides the gate if a sensor check requires bypass. |
| **`M`** | **`1`** | **Force Missing (Red Flag)** | Flags missing PPE, unlocks visual guidance pamphlet, and triggers regional audio alert directing the person to Spare Bin A. |
| **`R`** | — | **Re-Scan Current Worker** | Unlocks the scanner to re-evaluate the worker after they put on spare PPE. |
| **`N`** | — | **Next Worker** | Increments the worker ID counter and resets the gate for the next person in line. |
| **`H`** | — | **Halt / Resume** | Pauses the kiosk system and releases webcam hardware (powers off camera sensor). Pressing again immediately resumes scanning. |
| **`[`** | — | **Capture Helmet** | Saves raw helmet frame to `dataset/raw/helmet/`. |
| **`]`** | — | **Capture No-Helmet** | Saves raw bare head/cap frame to `dataset/raw/no_helmet/`. |
| **`{`** | — | **Capture Vest** | Saves raw safety vest frame to `dataset/raw/vest/`. |
| **`}`** | — | **Capture No-Vest** | Saves raw shirt/clothing frame to `dataset/raw/no_vest/`. |

---

## 📂 Project Structure
```
safesite-ai/
├── server.py                   # FastAPI application server & MJPEG camera streamer
├── vision_engine.py            # Vision pipeline, 0.45s grace window, Dual ONNX inference
├── audio_engine.py             # Multilingual voice playlist engine (Hindi, Bhojpuri, Maithili)
├── safesite_yolov8n.onnx       # Custom-trained 12.1 MB YOLOv8n Helmet neural network
├── safesite_vest_yolov8n.onnx  # Custom-trained 12.1 MB YOLOv8n Safety Vest neural network
├── prepare_dataset.py          # Helmet auto-annotator & multi-domain synthesizer
├── train_yolo.py               # Helmet model training & ONNX export pipeline
├── prepare_vest_dataset.py     # Vest auto-annotator & high-vis synthesizer
├── train_vest_model.py         # Vest model training & ONNX export pipeline
├── test_construction_simulation.py # Comprehensive 6-scenario stress test suite
├── collect_dataset.py          # Standalone camera snapshot collector with burst mode
├── collect_vest_dataset.py     # Standalone vest snapshot collector
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore patterns
└── static/
    ├── index.html              # Kiosk UI with visual pamphlet & contractor panel
    ├── css/
    │   └── style.css           # Cyber-Glassmorphism dark theme styling
    └── js/
        └── app.js              # Kiosk state polling, audio player & hotkey listeners
```
├── safesite_yolov8n.onnx  # Custom-trained 12.1 MB YOLOv8n ONNX neural network
├── prepare_dataset.py     # Smart auto-annotator & multi-domain synthesizer
├── train_yolo.py          # Model training & ONNX export pipeline
├── collect_dataset.py     # Standalone camera snapshot collector with burst mode
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignore patterns
└── static/
    ├── index.html         # Kiosk UI with visual pamphlet & contractor panel
    ├── css/
    │   └── style.css      # Cyber-Glassmorphism dark theme styling
    ├── js/
    │   └── app.js         # Frontend controller & audio sequence player
    └── audio/             # Pre-synthesized MP3 voice files
```
