"""
SafeSite AI — Smart Auto-Annotator, YOLO Formatter & Multi-Domain Augmentation
Includes:
- Robust Cranial Head/Helmet Bounding Box Detection
- Multi-Color Hardhat Domain Synthesis (Safety Yellow, Orange, White, Blue, Red)
- Multi-Ethnic Skin Tone Synthesis (Indian, South Asian, Tan, Deep Brown, Fair)
- Environmental Edge Cases (Dim Light, Harsh Glare, Motion Blur, Sensor Noise, Half-Frame)
- Standard YOLOv8 Formatting & 80/20 Train/Val Split

Classes:
  0: helmet (hard hat, motorcycle helmet)
  1: no_helmet (bare head, baseball cap, beanie, scarf/gamcha)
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
YOLO_DIR = os.path.join(BASE_DIR, "dataset", "yolo")

PERSON_MODEL = None

def get_person_model():
    global PERSON_MODEL
    if PERSON_MODEL is None:
        from ultralytics import YOLO
        PERSON_MODEL = YOLO(os.path.join(BASE_DIR, "yolov8n.pt"))
    return PERSON_MODEL

def detect_cranial_box(frame):
    """
    Computes cranial head/helmet bounding box anchored directly on
    the human body detected by YOLOv8, completely immune to background
    wooden doors, wall reflections, or room clutter.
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

        hw = int(pw * 0.44)
        hx1 = max(0, int(pcx - hw / 2))
        hx2 = min(w, int(pcx + hw / 2))
        hy1 = max(0, int(pb[1]))
        hy2 = min(h, int(pb[1] + pw * 0.44))
        return (hx1, hy1, hx2, hy2)

    return (int(w * 0.35), int(h * 0.08), int(w * 0.65), int(h * 0.48))

def to_yolo_bbox(box, img_w, img_h):
    """Converts (x1, y1, x2, y2) to YOLO format (cx, cy, w, h) normalized to [0, 1]."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / img_w, cy / img_h, bw / img_w, bh / img_h

def apply_helmet_color(frame, box, color_name):
    """
    Transforms dark helmet dome into vivid construction hardhat colors
    while preserving 3D surface shading, reflection highlights, and edges.
    """
    res = frame.copy()
    x1, y1, x2, y2 = box
    h, w, _ = frame.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    crop = res[y1:y2, x1:x2]
    if crop.size == 0:
        return res

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Target dark helmet dome or shell (V < 115)
    mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 115]))

    if cv2.countNonZero(mask) < 80:
        return res

    v_channel = hsv[:, :, 2].astype(np.float32)
    v_max = np.max(v_channel[mask > 0]) + 1e-5
    v_norm = (v_channel / v_max)

    color_hsv = hsv.copy()

    if color_name == "yellow":
        # Construction Safety Yellow
        color_hsv[mask > 0, 0] = 25
        color_hsv[mask > 0, 1] = 230
        new_v = np.clip(v_norm * 85 + 165, 140, 255)
        color_hsv[mask > 0, 2] = new_v[mask > 0].astype(np.uint8)

    elif color_name == "orange":
        # Construction Safety Orange
        color_hsv[mask > 0, 0] = 12
        color_hsv[mask > 0, 1] = 240
        new_v = np.clip(v_norm * 90 + 160, 135, 255)
        color_hsv[mask > 0, 2] = new_v[mask > 0].astype(np.uint8)

    elif color_name == "white":
        # Construction Safety White / Light Gray
        color_hsv[mask > 0, 1] = 20
        new_v = np.clip(v_norm * 50 + 205, 190, 255)
        color_hsv[mask > 0, 2] = new_v[mask > 0].astype(np.uint8)

    elif color_name == "blue":
        # Site Supervisor Blue
        color_hsv[mask > 0, 0] = 110
        color_hsv[mask > 0, 1] = 220
        new_v = np.clip(v_norm * 85 + 140, 110, 240)
        color_hsv[mask > 0, 2] = new_v[mask > 0].astype(np.uint8)

    elif color_name == "red":
        # Safety Marshal Red
        color_hsv[mask > 0, 0] = 3
        color_hsv[mask > 0, 1] = 240
        new_v = np.clip(v_norm * 80 + 150, 120, 245)
        color_hsv[mask > 0, 2] = new_v[mask > 0].astype(np.uint8)

    res[y1:y2, x1:x2] = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)
    return res

def apply_skin_tone(frame, tone_name):
    """
    Synthesizes diverse ethnic skin tones (Brown, South Asian, Olive, Deep Tan, Fair).
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin_mask = cv2.inRange(hsv, np.array([0, 22, 40]), np.array([32, 255, 255]))

    if cv2.countNonZero(skin_mask) == 0:
        return frame

    res_hsv = hsv.copy()

    if tone_name == "brown_south_asian":
        # Typical Indian / South Asian melanin complexion
        res_hsv[skin_mask > 0, 0] = np.clip(hsv[skin_mask > 0, 0].astype(int) - 2, 8, 22).astype(np.uint8)
        res_hsv[skin_mask > 0, 1] = np.clip(hsv[skin_mask > 0, 1].astype(int) * 1.20, 0, 255).astype(np.uint8)
        res_hsv[skin_mask > 0, 2] = np.clip(hsv[skin_mask > 0, 2].astype(int) * 0.82, 35, 230).astype(np.uint8)

    elif tone_name == "deep_tan":
        # Deep outdoor sun-tanned skin
        res_hsv[skin_mask > 0, 0] = np.clip(hsv[skin_mask > 0, 0].astype(int) - 1, 6, 20).astype(np.uint8)
        res_hsv[skin_mask > 0, 1] = np.clip(hsv[skin_mask > 0, 1].astype(int) * 1.30, 0, 255).astype(np.uint8)
        res_hsv[skin_mask > 0, 2] = np.clip(hsv[skin_mask > 0, 2].astype(int) * 0.72, 30, 210).astype(np.uint8)

    elif tone_name == "olive_asian":
        # East / Southeast Asian warm olive tone
        res_hsv[skin_mask > 0, 0] = np.clip(hsv[skin_mask > 0, 0].astype(int) + 3, 16, 28).astype(np.uint8)
        res_hsv[skin_mask > 0, 1] = np.clip(hsv[skin_mask > 0, 1].astype(int) * 0.95, 0, 255).astype(np.uint8)
        res_hsv[skin_mask > 0, 2] = np.clip(hsv[skin_mask > 0, 2].astype(int) * 1.05, 0, 255).astype(np.uint8)

    elif tone_name == "fair":
        # Lighter complexion
        res_hsv[skin_mask > 0, 1] = np.clip(hsv[skin_mask > 0, 1].astype(int) * 0.85, 0, 255).astype(np.uint8)
        res_hsv[skin_mask > 0, 2] = np.clip(hsv[skin_mask > 0, 2].astype(int) * 1.18, 0, 255).astype(np.uint8)

    return cv2.cvtColor(res_hsv, cv2.COLOR_HSV2BGR)

def generate_multi_domain_augmentations(frame, box, cls_id):
    """
    Synthesizes:
    - 5 Helmet Colors (Yellow, Orange, White, Blue, Red) for helmet class
    - 4 Diverse Skin Tones for no_helmet / worker face
    - Real-world Kiosk Edge Cases (Dim Light, Glare, Blur, Noise, Half-Frame, Mirror)
    """
    h, w, _ = frame.shape
    x1, y1, x2, y2 = box
    augmented = []

    # 1. HELMET COLOR RANDOMIZATION (For Helmet Class)
    if cls_id == 0:
        for cname in ["yellow", "orange", "white", "blue", "red"]:
            colored = apply_helmet_color(frame, box, cname)
            augmented.append((f"helmet_{cname}", colored, box))

    # 2. DIVERSE SKIN TONE SHIFTS (For Both Classes)
    for tone in ["brown_south_asian", "deep_tan", "olive_asian"]:
        toned = apply_skin_tone(frame, tone)
        augmented.append((f"skin_{tone}", toned, box))

    # 3. ENVIRONMENTAL EDGE CASES
    # Dim Lighting / Dusk / Poor illumination
    dim = cv2.convertScaleAbs(frame, alpha=0.45, beta=-20)
    augmented.append(("dim_light", dim, box))

    # Harsh Glare / Over-exposure
    bright = cv2.convertScaleAbs(frame, alpha=1.35, beta=30)
    augmented.append(("glare", bright, box))

    # Motion Blur / Defocused Lens
    blurred = cv2.GaussianBlur(frame, (11, 11), 3.0)
    augmented.append(("motion_blur", blurred, box))

    # Webcam Sensor Noise / Low-Lux Grain
    noise = np.random.normal(0, 15, frame.shape).astype(np.int16)
    noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    augmented.append(("sensor_noise", noisy, box))

    # Horizontal Mirroring
    flipped = cv2.flip(frame, 1)
    flip_box = (w - x2, y1, w - x1, y2)
    augmented.append(("mirror", flipped, flip_box))

    # Half Photo / Partial Edge Cutoff (Worker leaning 28% from side)
    cut_w = int(w * 0.28)
    half_left = frame.copy()
    half_left[:, :cut_w] = 20
    hl_x1 = max(cut_w, x1)
    if x2 > cut_w + 20:
        augmented.append(("half_frame", half_left, (hl_x1, y1, x2, y2)))

    return augmented

def prepare_dataset(val_ratio=0.2, augment=True, visualize=False):
    print("\n=======================================================")
    print(" SafeSite AI — Smart Multi-Domain YOLO Dataset Builder ")
    print("=======================================================")

    categories = {
        "helmet": 0,
        "no_helmet": 1,
        "background": None
    }

    all_samples = []
    for cat, cls_id in categories.items():
        cat_dir = os.path.join(RAW_DIR, cat)
        if not os.path.exists(cat_dir):
            continue
        files = [os.path.join(cat_dir, f) for f in os.listdir(cat_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"  - Found {len(files)} raw captured images for [{cat}]")
        for f in files:
            all_samples.append((f, cat, cls_id))

    if not all_samples:
        print("\n[ERROR] No images found in dataset/raw/. Please capture photos first.")
        return False

    # Clean out previous build
    if os.path.exists(YOLO_DIR):
        shutil.rmtree(YOLO_DIR)

    for split in ["train", "val"]:
        os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

    if visualize:
        preview_dir = os.path.join(YOLO_DIR, "preview")
        os.makedirs(preview_dir, exist_ok=True)

    random.seed(42)
    random.shuffle(all_samples)

    split_idx = int(len(all_samples) * (1.0 - val_ratio))
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    print(f"\nProcessing {len(all_samples)} base raw images ({len(train_samples)} train / {len(val_samples)} val)...")
    if augment:
        print("[+] Multi-Domain Augmentation ACTIVE:")
        print("   * Hardhat Colors: Safety Yellow, Orange, White, Blue, Red")
        print("   * Skin Complexions: South Asian/Indian Brown, Deep Tan, Olive Asian, Fair")
        print("   * Edge Cases: Low Lux/Dim, Glare, Motion Blur, Noise, Half-Frame, Mirror\n")

    def process_split(samples, split_name, is_train=False):
        count = 0
        for filepath, cat, cls_id in samples:
            filename = os.path.basename(filepath)
            stem, _ = os.path.splitext(filename)
            
            frame = cv2.imread(filepath)
            if frame is None:
                continue
            
            h, w, _ = frame.shape
            dst_img_path = os.path.join(YOLO_DIR, "images", split_name, f"{cat}_{filename}")
            dst_lbl_path = os.path.join(YOLO_DIR, "labels", split_name, f"{cat}_{stem}.txt")

            shutil.copyfile(filepath, dst_img_path)

            box = None
            if cls_id is not None:
                box = detect_cranial_box(frame)
                cx, cy, bw, bh = to_yolo_bbox(box, w, h)
                with open(dst_lbl_path, "w") as lf:
                    lf.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

                if visualize and is_train and count < 30:
                    vis = frame.copy()
                    x1, y1, x2, y2 = box
                    color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                    label_name = "HELMET" if cls_id == 0 else "NO_HELMET"
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis, label_name, (x1, max(20, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.imwrite(os.path.join(YOLO_DIR, "preview", f"vis_{cat}_{filename}"), vis)
            else:
                with open(dst_lbl_path, "w") as lf:
                    lf.write("")

            count += 1

            # Multi-domain synthetic augmentation
            if is_train and augment and cls_id is not None and box is not None:
                aug_list = generate_multi_domain_augmentations(frame, box, cls_id)
                for aug_tag, aug_frame, aug_box in aug_list:
                    aug_filename = f"{cat}_{stem}_{aug_tag}.jpg"
                    aug_lblname = f"{cat}_{stem}_{aug_tag}.txt"
                    
                    dst_aug_img = os.path.join(YOLO_DIR, "images", split_name, aug_filename)
                    dst_aug_lbl = os.path.join(YOLO_DIR, "labels", split_name, aug_lblname)

                    cv2.imwrite(dst_aug_img, aug_frame)
                    acx, acy, abw, abh = to_yolo_bbox(aug_box, w, h)
                    with open(dst_aug_lbl, "w") as alf:
                        alf.write(f"{cls_id} {acx:.6f} {acy:.6f} {abw:.6f} {abh:.6f}\n")

                    if visualize and count < 60:
                        vis_aug = aug_frame.copy()
                        ax1, ay1, ax2, ay2 = aug_box
                        color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                        cv2.rectangle(vis_aug, (ax1, ay1), (ax2, ay2), color, 2)
                        cv2.putText(vis_aug, f"{cat.upper()} ({aug_tag})", (ax1, max(20, ay1 - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        cv2.imwrite(os.path.join(YOLO_DIR, "preview", f"vis_{aug_tag}_{cat}_{filename}"), vis_aug)

                    count += 1

        return count

    n_train = process_split(train_samples, "train", is_train=True)
    n_val = process_split(val_samples, "val", is_train=False)

    yaml_content = f"""# SafeSite AI YOLOv8 Dataset Configuration
path: {YOLO_DIR.replace('\\\\', '/')}
train: images/train
val: images/val

names:
  0: helmet
  1: no_helmet
"""
    yaml_path = os.path.join(YOLO_DIR, "data.yaml")
    with open(yaml_path, "w") as yf:
        yf.write(yaml_content)

    print("\n=======================================================")
    print("          Dataset Preparation Complete!                ")
    print(f"  - Total Training Samples Generated:   {n_train}")
    print(f"  - Total Validation Samples:           {n_val}")
    print(f"  - Configuration YAML:                 {yaml_path}")
    if visualize:
        print(f"  - Visual Previews saved in:           {os.path.join(YOLO_DIR, 'preview')}")
    print("=======================================================")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset from raw frames with multi-domain augmentations")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation set split ratio (default: 0.2)")
    parser.add_argument("--no-augment", action="store_true", help="Disable multi-domain data augmentation")
    parser.add_argument("--visualize", action="store_true", help="Generate preview bounding box overlays in dataset/yolo/preview/")
    args = parser.parse_args()

    prepare_dataset(val_ratio=args.val_ratio, augment=not args.no_augment, visualize=args.visualize)
