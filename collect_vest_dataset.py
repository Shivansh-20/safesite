"""
SafeSite AI — Dedicated High-Vis Safety Vest Dataset Collector
Allows rapid, isolated capture of training frames specifically for Safety Vests:
- [1] or [V] : Save as VEST (High-Visibility Neon Lime/Orange Vest with Reflective Stripes)
- [2] or [N] : Save as NO_VEST (Regular shirts, flannel, jackets, bare chest, aprons)
- [3] or [B] : Save as BACKGROUND (Empty kiosk view)
- [SPACE]    : Toggle Continuous Auto-Burst Capture (1 snapshot every 400ms)
- [Q] or ESC : Quit collector
"""

import os
import cv2
import time
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "raw")

CATEGORIES = {
    "vest": os.path.join(DATASET_DIR, "vest"),
    "no_vest": os.path.join(DATASET_DIR, "no_vest"),
    "background": os.path.join(DATASET_DIR, "background"),
}

for path in CATEGORIES.values():
    os.makedirs(path, exist_ok=True)

def get_counts():
    return {
        cat: len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        for cat, p in CATEGORIES.items()
    }

def save_frame(frame, category):
    timestamp = int(time.time() * 1000)
    filename = f"{category}_{timestamp}.jpg"
    filepath = os.path.join(CATEGORIES[category], filename)
    cv2.imwrite(filepath, frame)
    return filename

def main():
    parser = argparse.ArgumentParser(description="SafeSite AI Vest Dataset Collector")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    args = parser.parse_args()

    print("\n=======================================================")
    print("      SafeSite AI — Safety Vest Dataset Collector      ")
    print("=======================================================")
    print("Hotkeys:")
    print("  [1] or [V] : Capture VEST snapshot (High-Vis Safety Vest)")
    print("  [2] or [N] : Capture NO_VEST snapshot (Shirts, plain clothing)")
    print("  [3] or [B] : Capture BACKGROUND snapshot (Empty room)")
    print("  [SPACE]    : Toggle Auto-Burst Capture (every 400ms)")
    print("  [Q] or ESC : Exit")
    print("=======================================================\n")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {args.camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_saved_msg = "Ready to record vest data"
    last_saved_time = 0
    auto_burst = False
    burst_category = "vest"
    last_burst_time = 0

    window_name = "SafeSite AI - Vest Dataset Studio"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera")
            break

        counts = get_counts()
        display = frame.copy()
        h, w, _ = display.shape

        # Draw Torso / Chest Alignment Target Guide
        tx1, ty1 = int(w * 0.20), int(h * 0.35)
        tx2, ty2 = int(w * 0.80), int(h * 0.95)
        cv2.rectangle(display, (tx1, ty1), (tx2, ty2), (0, 240, 255), 1)
        cv2.putText(display, "CHEST / VEST ALIGNMENT ZONE", (tx1 + 10, ty1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 1)

        # Header Bar
        cv2.rectangle(display, (0, 0), (w, 40), (20, 20, 30), -1)
        cv2.putText(display, "SAFESITE AI: VEST DATASET STUDIO", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 240, 255), 2)

        # Footer Status Bar
        cv2.rectangle(display, (0, h - 55), (w, h), (20, 20, 30), -1)
        stat_text = f"🦺 Vest: {counts['vest']}/50  |  👔 No-Vest: {counts['no_vest']}/50  |  Empty: {counts['background']}/20"
        cv2.putText(display, stat_text, (15, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        if time.time() - last_saved_time < 2.0:
            cv2.putText(display, last_saved_msg, (15, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        if auto_burst:
            cv2.circle(display, (w - 30, 20), 8, (0, 0, 255), -1)
            cv2.putText(display, f"BURST ({burst_category.upper()})", (w - 180, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            if time.time() - last_burst_time >= 0.4:
                fn = save_frame(frame, burst_category)
                last_burst_time = time.time()
                last_saved_msg = f"[+] Auto-Saved: {fn}"
                last_saved_time = time.time()

        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord('q'), 27]:
            break
        elif key in [ord('1'), ord('v'), ord('V')]:
            fn = save_frame(frame, "vest")
            last_saved_msg = f"[+] Saved VEST: {fn}"
            last_saved_time = time.time()
            burst_category = "vest"
        elif key in [ord('2'), ord('n'), ord('N')]:
            fn = save_frame(frame, "no_vest")
            last_saved_msg = f"[+] Saved NO_VEST: {fn}"
            last_saved_time = time.time()
            burst_category = "no_vest"
        elif key in [ord('3'), ord('b'), ord('B')]:
            fn = save_frame(frame, "background")
            last_saved_msg = f"[+] Saved BACKGROUND: {fn}"
            last_saved_time = time.time()
            burst_category = "background"
        elif key == 32:  # Spacebar
            auto_burst = not auto_burst
            last_saved_msg = f"Auto-Burst {'STARTED (' + burst_category.upper() + ')' if auto_burst else 'STOPPED'}"
            last_saved_time = time.time()

    cap.release()
    cv2.destroyAllWindows()
    print("\nDataset collector closed.")
    print("Current Totals:", get_counts())

if __name__ == "__main__":
    main()
