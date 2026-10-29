"""
SafeSite AI — Interactive Dataset Collector Tool
Allows rapid capture of training frames directly from webcam with live HUD overlay,
sample counters, and optional auto-burst capture mode.

Keys:
  [1] or [H] : Save as HELMET (motorcycle helmet, construction hardhat)
  [2] or [N] : Save as NO_HELMET (bare head, baseball cap, beanie, scarf/gamcha)
  [3] or [B] : Save as BACKGROUND (empty room / background view)
  [SPACE]    : Toggle Continuous Auto-Burst Capture (1 snapshot every 400ms)
  [Q] or ESC : Quit collector
"""

import os
import cv2
import time
import argparse

BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "raw")

CATEGORIES = {
    "helmet": os.path.join(DATASET_DIR, "helmet"),
    "no_helmet": os.path.join(DATASET_DIR, "no_helmet"),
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
    parser = argparse.ArgumentParser(description="SafeSite AI Dataset Collector")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    args = parser.parse_args()

    print("\n=======================================================")
    print("      SafeSite AI — Training Dataset Collector         ")
    print("=======================================================")
    print("Hotkeys:")
    print("  [1] or [H] : Capture HELMET snapshot")
    print("  [2] or [N] : Capture NO_HELMET snapshot (caps, bare head)")
    print("  [3] or [B] : Capture BACKGROUND snapshot (empty room)")
    print("  [SPACE]    : Toggle Auto-Burst Capture (every 400ms)")
    print("  [Q] or ESC : Exit")
    print("=======================================================\n")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera {args.camera}. If server.py is running, either stop it or use the web kiosk capture hotkeys.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    burst_active = False
    burst_category = "helmet"
    last_burst_time = 0
    last_saved_msg = "Ready to record"
    last_saved_time = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Failed to read frame from webcam.")
            break

        now = time.time()
        counts = get_counts()

        # Handle burst capture
        if burst_active and (now - last_burst_time >= 0.40):
            last_burst_time = now
            fname = save_frame(frame, burst_category)
            last_saved_msg = f"BURST: Saved {burst_category} (#{counts[burst_category] + 1})"
            last_saved_time = now

        # Draw HUD Overlay
        h, w, _ = frame.shape
        display = frame.copy()

        # Semi-transparent top bar
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, 85), (20, 20, 25), -1)
        cv2.rectangle(overlay, (0, h - 35), (w, h), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

        # Counters
        c_helm = counts["helmet"]
        c_no = counts["no_helmet"]
        c_bg = counts["background"]

        cv2.putText(display, f"HELMET (1/H): {c_helm}/50", (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 255, 100), 2)
        cv2.putText(display, f"NO HELMET (2/N): {c_no}/50", (220, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (50, 100, 255), 2)
        cv2.putText(display, f"BACKGROUND (3/B): {c_bg}/20", (450, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 200, 50), 2)

        # Burst status
        if burst_active:
            cv2.putText(display, f"🔴 BURST ACTIVE: Auto-saving [{burst_category.upper()}] | SPACE to stop",
                        (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 60, 255), 2)
        else:
            cv2.putText(display, f"Mode: Manual Capture | Press [SPACE] for Burst | Target: ~40-50 each",
                        (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

        # Last saved feedback
        if now - last_saved_time < 2.0:
            cv2.putText(display, f"✓ {last_saved_msg}", (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        else:
            cv2.putText(display, "Press 1: Helmet | 2: No-Helmet | 3: Background | SPACE: Auto-Burst | Q: Exit",
                        (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        cv2.imshow("SafeSite AI — Training Dataset Collector", display)
        key = cv2.waitKey(20) & 0xFF

        if key in [ord('q'), ord('Q'), 27]: # 27 is ESC
            break
        elif key in [ord('1'), ord('h'), ord('H')]:
            fname = save_frame(frame, "helmet")
            last_saved_msg = f"Saved HELMET ({counts['helmet'] + 1})"
            last_saved_time = now
            burst_category = "helmet"
        elif key in [ord('2'), ord('n'), ord('N')]:
            fname = save_frame(frame, "no_helmet")
            last_saved_msg = f"Saved NO_HELMET ({counts['no_helmet'] + 1})"
            last_saved_time = now
            burst_category = "no_helmet"
        elif key in [ord('3'), ord('b'), ord('B')]:
            fname = save_frame(frame, "background")
            last_saved_msg = f"Saved BACKGROUND ({counts['background'] + 1})"
            last_saved_time = now
            burst_category = "background"
        elif key == ord(' '):
            burst_active = not burst_active
            if burst_active:
                last_burst_time = now
                print(f"[BURST START] Capturing continuous frames for: {burst_category.upper()}")
            else:
                print("[BURST STOP] Paused.")

    cap.release()
    cv2.destroyAllWindows()

    final_counts = get_counts()
    print("\n=======================================================")
    print("              Capture Session Summary                  ")
    print(f"  • Helmet samples:     {final_counts['helmet']}")
    print(f"  • No-Helmet samples:  {final_counts['no_helmet']}")
    print(f"  • Background samples: {final_counts['background']}")
    print("=======================================================")
    print("Next step: Run `python prepare_dataset.py` to auto-label & generate YOLO training files!\n")

if __name__ == "__main__":
    main()
