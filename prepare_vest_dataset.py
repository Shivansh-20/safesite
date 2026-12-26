"""
SafeSite AI — Safety Vest Auto-Annotator, Synthesizer & YOLO Formatter
Includes:
- Robust Upper-Torso / Chest Bounding Box Detection anchored on YOLO person priors
- High-Vis Safety Vest Domain Synthesis (Fluorescent Lime Green, Safety Orange, Silver Retro-Reflective Tape)
- Environmental Edge Cases (Low-Lux Dusk, Glare, Motion Blur, Sensor Noise)
- Standard YOLOv8 Formatting in `dataset/vest_yolo/` with 80/20 Train/Val Split

Classes:
  0: vest (High-visibility reflective safety vest)
  1: no_vest (Normal shirt, jacket, undershirt, bare torso)
"""

import os
import cv2
import glob
import random
import shutil
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
YOLO_DIR = os.path.join(BASE_DIR, "dataset", "vest_yolo")

PERSON_MODEL = None

def get_person_model():
    global PERSON_MODEL
    if PERSON_MODEL is None:
        from ultralytics import YOLO
        PERSON_MODEL = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    return PERSON_MODEL

def detect_torso_box(frame):
    """
    Computes upper torso / chest bounding box anchored directly on
    the human body detected by YOLOv8, completely immune to room clutter.
    Returns (x1, y1, x2, y2).
    """
    h, w, _ = frame.shape
    model = get_person_model()
    results = model(frame, verbose=False)

    persons = [b for b in results[0].boxes if int(b.cls[0]) == 0 and float(b.conf[0]) > 0.40]
    if persons:
        mid_x = w / 2.0
        best_p = min(persons, key=lambda b: abs((float(b.xyxy[0][0]) + float(b.xyxy[0][2])) / 2.0 - mid_x))
        pb = best_p.xyxy[0].tolist()
        pw = pb[2] - pb[0]
        pcx = (pb[0] + pb[2]) / 2.0

        # Torso spans from below neckline down to midriff/waist
        tw = int(pw * 0.70)
        tx1 = max(0, int(pcx - tw / 2))
        tx2 = min(w, int(pcx + tw / 2))
        ty1 = max(0, int(pb[1] + pw * 0.35))
        ty2 = min(h, int(pb[1] + pw * 1.05))
        return (tx1, ty1, tx2, ty2)

    return (int(w * 0.25), int(h * 0.35), int(w * 0.75), int(h * 0.85))

def to_yolo_bbox(box, img_w, img_h):
    """Converts (x1, y1, x2, y2) to YOLO format (cx, cy, w, h) normalized to [0, 1]."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h

def apply_safety_vest_overlay(frame, torso_box, vest_type="lime"):
    """
    Synthesizes realistic high-visibility safety vest texture onto upper torso:
    - Fluorescent Lime Yellow or Safety Orange fabric
    - Retro-reflective silver tape (horizontal torso band + dual vertical shoulder stripes)
    """
    res = frame.copy()
    x1, y1, x2, y2 = torso_box
    h, w, _ = frame.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = res[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
        return res

    ch, cw, _ = crop.shape
    vest_mask = np.zeros((ch, cw), dtype=np.uint8)

    # V-neck shape cutout for realistic safety vest
    pts = np.array([
        [int(cw * 0.15), 0],
        [int(cw * 0.85), 0],
        [int(cw * 0.95), ch],
        [int(cw * 0.05), ch]
    ], np.int32)
    cv2.fillPoly(vest_mask, [pts], 255)

    # Neck opening cutout
    neck_pts = np.array([
        [int(cw * 0.35), 0],
        [int(cw * 0.65), 0],
        [int(cw * 0.50), int(ch * 0.45)]
    ], np.int32)
    cv2.fillPoly(vest_mask, [neck_pts], 0)

    # Base fluorescent color
    if vest_type == "lime":
        color_bgr = np.array([20, 235, 200], dtype=np.uint8)  # Neon Lime Yellow
    else:
        color_bgr = np.array([10, 120, 255], dtype=np.uint8)  # Safety Orange

    vest_layer = np.full_like(crop, color_bgr)

    # Retro-reflective silver stripes (horizontal band across chest)
    band_y1, band_y2 = int(ch * 0.60), int(ch * 0.72)
    vest_layer[band_y1:band_y2, :] = [210, 215, 220]

    # Dual vertical shoulder reflective stripes
    s1_x1, s1_x2 = int(cw * 0.24), int(cw * 0.32)
    s2_x1, s2_x2 = int(cw * 0.68), int(cw * 0.76)
    vest_layer[:, s1_x1:s1_x2] = [210, 215, 220]
    vest_layer[:, s2_x1:s2_x2] = [210, 215, 220]

    # Blend with original fabric wrinkles/shading
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    shading = cv2.merge([gray, gray, gray])
    shaded_vest = np.clip(vest_layer.astype(np.float32) * (0.5 + 0.5 * shading), 0, 255).astype(np.uint8)

    # Masked blend
    mask_3d = cv2.merge([vest_mask, vest_mask, vest_mask]) > 0
    alpha = 0.85
    crop[mask_3d] = (crop[mask_3d] * (1.0 - alpha) + shaded_vest[mask_3d] * alpha).astype(np.uint8)
    res[y1:y2, x1:x2] = crop

    return res

def augment_lighting(image, alpha=1.0, beta=0):
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

def augment_blur(image, ksize=9):
    return cv2.GaussianBlur(image, (ksize, ksize), 0)

def augment_noise(image, sigma=15):
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    res = image.astype(np.float32) + noise
    return np.clip(res, 0, 255).astype(np.uint8)

def prepare_vest_dataset():
    print("=" * 65)
    print(" SafeSite AI — Safety Vest Dataset Auto-Annotator & Synthesizer ")
    print("=" * 65)

    raw_vest_dir = os.path.join(RAW_DIR, "vest")
    raw_no_vest_dir = os.path.join(RAW_DIR, "no_vest")
    raw_bg_dir = os.path.join(RAW_DIR, "background")

    os.makedirs(raw_vest_dir, exist_ok=True)
    os.makedirs(raw_no_vest_dir, exist_ok=True)

    # Use no_helmet / raw files as base workers if raw vest directory is initially empty
    vest_files = glob.glob(os.path.join(raw_vest_dir, "*.*"))
    no_vest_files = glob.glob(os.path.join(raw_no_vest_dir, "*.*"))

    # Fallback to general worker pool if specific vest folder is nascent
    if len(no_vest_files) == 0:
        no_vest_files = glob.glob(os.path.join(RAW_DIR, "no_helmet", "*.*")) + glob.glob(os.path.join(RAW_DIR, "helmet", "*.*"))

    print(f"[*] Found: {len(vest_files)} raw vest, {len(no_vest_files)} base worker frames.")

    # Reset YOLO vest directory
    if os.path.exists(YOLO_DIR):
        shutil.rmtree(YOLO_DIR)

    for split in ["train", "val"]:
        os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

    samples = []

    # 1. Process Real / Synthesized High-Vis Vests
    print("[*] Generating multi-domain High-Vis Vest variations (Lime & Orange)...")
    base_workers = no_vest_files[:50]
    
    # Real vest files (if collected)
    for vf in vest_files:
        img = cv2.imread(vf)
        if img is not None:
            box = detect_torso_box(img)
            samples.append((img, box, 0, "real_vest"))

    # Synthesized High-Vis Vest samples (Lime Yellow & Safety Orange across lighting/noise)
    for img_path in base_workers:
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w, _ = img.shape
        torso_box = detect_torso_box(img)

        # 1A. Fluorescent Lime Yellow
        vest_lime = apply_safety_vest_overlay(img, torso_box, "lime")
        samples.append((vest_lime, torso_box, 0, "synth_lime"))

        # 1B. Safety Orange
        vest_orange = apply_safety_vest_overlay(img, torso_box, "orange")
        samples.append((vest_orange, torso_box, 0, "synth_orange"))

        # 1C. Low-Lux Dusk Lighting
        samples.append((augment_lighting(vest_lime, 0.45, -15), torso_box, 0, "lime_dusk"))

        # 1D. Optical Blur & Sensor Noise
        samples.append((augment_blur(vest_orange, 7), torso_box, 0, "orange_blur"))
        samples.append((augment_noise(vest_lime, 15), torso_box, 0, "lime_noise"))

    # 2. Process No-Vest Samples (Regular Shirts, Plain Clothes, Undershirts)
    print("[*] Processing No-Vest baseline samples...")
    for img_path in base_workers:
        img = cv2.imread(img_path)
        if img is None:
            continue
        torso_box = detect_torso_box(img)

        # Plain shirt baseline
        samples.append((img, torso_box, 1, "no_vest_base"))
        # Lighting variations
        samples.append((augment_lighting(img, 0.50, -10), torso_box, 1, "no_vest_dim"))
        samples.append((augment_blur(img, 7), torso_box, 1, "no_vest_blur"))

    # 3. Empty Backgrounds
    bg_files = glob.glob(os.path.join(raw_bg_dir, "*.*"))
    for bg_path in bg_files:
        bg_img = cv2.imread(bg_path)
        if bg_img is not None:
            samples.append((bg_img, None, -1, "bg"))

    random.seed(42)
    random.shuffle(samples)

    total_samples = len(samples)
    val_count = int(total_samples * 0.20)
    print(f"[*] Total Augmented Vest Samples: {total_samples} (Train: {total_samples - val_count}, Val: {val_count})")

    for idx, (img, box, cls_id, tag) in enumerate(samples):
        split = "val" if idx < val_count else "train"
        fname = f"vest_sample_{idx:05d}_{tag}"

        img_path = os.path.join(YOLO_DIR, "images", split, f"{fname}.jpg")
        lbl_path = os.path.join(YOLO_DIR, "labels", split, f"{fname}.txt")

        cv2.imwrite(img_path, img)

        if box is not None and cls_id >= 0:
            cx, cy, bw, bh = to_yolo_bbox(box, img.shape[1], img.shape[0])
            with open(lbl_path, "w") as f:
                f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        else:
            open(lbl_path, "w").close()

    # Generate data.yaml
    yaml_content = f"""path: {YOLO_DIR}
train: images/train
val: images/val

names:
  0: vest
  1: no_vest
"""
    with open(os.path.join(YOLO_DIR, "data.yaml"), "w") as f:
        f.write(yaml_content)

    print("[SUCCESS] Vest dataset successfully generated in dataset/vest_yolo/data.yaml\n")
    return True

if __name__ == "__main__":
    prepare_vest_dataset()
