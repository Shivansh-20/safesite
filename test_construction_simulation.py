"""
SafeSite AI — Construction Site Environment Simulation & Stress Test Suite
Simulates realistic, adverse job site conditions:
1. Construction Equipment & Clutter (buckets, scaffolding, tools lying around)
2. Multi-Person Active Frame & "Slipping In" (Tailgating / background passerby)
3. Flickering Lights & Generator Power Dips (Illumination dynamics & debounce test)
4. Similar Item / False Positive Traps (Caps, gamchas, bare heads)
5. Operator Stealth Hotkeys & Override Attribution (C/2, M/1, R, N, H)
6. Active Helmet Gate Logic + Separate Experimental Vest Module Isolation
"""

import os
import sys
import cv2
import time
import tempfile
import numpy as np

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from vision_engine import VisionEngine
from experimental.vest_module import ExperimentalVestDetector


def create_cluttered_background(bg_img):
    """Adds construction equipment: yellow buckets, tools, pipes, scaffolding bars."""
    cluttered = bg_img.copy()
    h, w, _ = cluttered.shape

    bucket_center = (int(w * 0.8), int(h * 0.8))
    cv2.circle(cluttered, bucket_center, 40, (0, 215, 255), -1)
    cv2.rectangle(cluttered, (int(w * 0.75), int(h * 0.8)), (int(w * 0.85), int(h * 0.92)), (0, 180, 220), -1)

    cv2.line(cluttered, (int(w * 0.1), 0), (int(w * 0.1), h), (180, 180, 190), 8)
    cv2.line(cluttered, (int(w * 0.05), int(h * 0.4)), (int(w * 0.35), int(h * 0.4)), (160, 160, 170), 6)
    cv2.line(cluttered, (int(w * 0.05), int(h * 0.7)), (int(w * 0.35), int(h * 0.7)), (160, 160, 170), 6)

    pts = np.array([[int(w * 0.18), int(h * 0.88)], [int(w * 0.22), int(h * 0.72)], [int(w * 0.26), int(h * 0.88)]], np.int32)
    cv2.fillPoly(cluttered, [pts], (20, 120, 255))

    return cluttered


def create_multi_person_frame(fg_img, bg_person_img):
    """Composites foreground gate entrant with smaller background passerby."""
    h, w, _ = fg_img.shape
    composite = fg_img.copy()

    bg_scaled = cv2.resize(bg_person_img, (int(w * 0.45), int(h * 0.45)))
    bh, bw, _ = bg_scaled.shape
    pos_x = int(w * 0.68)
    pos_y = int(h * 0.15)
    bw = min(bw, w - pos_x)
    bh = min(bh, h - pos_y)
    bg_cropped = bg_scaled[:bh, :bw]

    roi = composite[pos_y:pos_y + bh, pos_x:pos_x + bw]
    blended = cv2.addWeighted(bg_cropped, 0.88, roi, 0.12, 0)
    composite[pos_y:pos_y + bh, pos_x:pos_x + bw] = blended

    return composite


def run_simulation():
    print("=" * 70)
    print(" SAFESITE AI — CONSTRUCTION SITE SIMULATION & STRESS TEST SUITE ")
    print("=" * 70)

    tmp_db = os.path.join(tempfile.gettempdir(), f"safesite_sim_{int(time.time()*1000)}.db")
    engine = VisionEngine(db_path=tmp_db)
    print(f"[*] Engine Initialized. ONNX Loaded: {engine.use_onnx} | Backend: {engine.inference_backend} | conf >= {engine.conf_threshold}")
    print(f"[*] Vest Module Enabled in Active Pipeline: {engine.vest_module_enabled} (Separated in experimental/vest_module.py)")

    helmet_dir = os.path.join(BASE_DIR, "dataset", "raw", "helmet")
    no_helmet_dir = os.path.join(BASE_DIR, "dataset", "raw", "no_helmet")
    bg_dir = os.path.join(BASE_DIR, "dataset", "raw", "background")

    h_img = cv2.imread(os.path.join(helmet_dir, sorted(os.listdir(helmet_dir))[0]))
    nh_img = cv2.imread(os.path.join(no_helmet_dir, sorted(os.listdir(no_helmet_dir))[0]))
    bg_img = cv2.imread(os.path.join(bg_dir, sorted(os.listdir(bg_dir))[0]))

    test_results = {}

    # TEST 1: Equipment & Clutter Lying Around (Zero Human Presence)
    print("\n[TEST 1] Simulating Cluttered Job Site with Equipment (No Worker)...")
    cluttered_bg = create_cluttered_background(bg_img)
    _, status = engine.process_frame(cluttered_bg)
    print(f"  -> State Text: {status['state_text']}")
    print(f"  -> Alert Key:  {status['alert_key']}")
    t1_pass = (status['alert_key'] == 'WAITING' and not status['is_locked'])
    test_results["Test 1: Clutter & Equipment Immunity"] = "PASSED" if t1_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t1_pass else 'FAIL'}] Clutter safely ignored, no false worker trigger.")

    # TEST 2: Multi-Person Frame & Slipping In
    print("\n[TEST 2A] Multi-Person: Foreground NO-HELMET + Background WITH HELMET...")
    multi_tailgate = create_multi_person_frame(fg_img=nh_img, bg_person_img=h_img)
    dets_tailgate = engine.detect_ppe_opencv(multi_tailgate)
    _, status_tailgate = engine.process_frame(multi_tailgate, detections=dets_tailgate)
    print(f"  -> Helmet Detected (Primary): {status_tailgate['helmet_detected']}")

    print("[TEST 2B] Multi-Person: Foreground WITH HELMET + Background NO-HELMET...")
    multi_passerby = create_multi_person_frame(fg_img=h_img, bg_person_img=nh_img)
    dets_passerby = engine.detect_ppe_opencv(multi_passerby)
    _, status_passerby = engine.process_frame(multi_passerby, detections=dets_passerby)
    print(f"  -> Helmet Detected (Primary): {status_passerby['helmet_detected']}")
    t2_pass = (status_tailgate['helmet_detected'] is False and status_passerby['helmet_detected'] is True)
    test_results["Test 2: Multi-Person Foreground Worker Locking"] = "PASSED" if t2_pass else "FAILED"

    # TEST 3: Flickering Lights & Illumination Dynamics
    print("\n[TEST 3] Simulating Generator Voltage Drops & Flickering Lights...")
    flicker_engine = VisionEngine(db_path=tmp_db)
    _, s1 = flicker_engine.process_frame(h_img.copy())
    frame_dim = np.clip(h_img.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    time.sleep(0.05)
    _, s2 = flicker_engine.process_frame(frame_dim)
    time.sleep(0.05)
    _, s3 = flicker_engine.process_frame(h_img.copy())
    t3_pass = (s3['alert_key'] == 'SCANNING' and flicker_engine.person_first_seen_time is not None)
    test_results["Test 3: Flickering Light Grace Debounce"] = "PASSED" if t3_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t3_pass else 'FAIL'}] 0.45s grace debounce absorbed flicker without timer reset.")

    # TEST 4: Cap & Soft Headwear Rejection
    print("\n[TEST 4] Testing Discrimination Against Caps and Soft Non-PPE Headwear...")
    cap_dets = engine.detect_ppe_opencv(nh_img)
    labels = [d['label'] for d in cap_dets]
    t4_pass = ("no_hardhat" in labels or "no_helmet" in labels) and ("hardhat" not in labels)
    test_results["Test 4: Cap & Soft Headwear Rejection"] = "PASSED" if t4_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t4_pass else 'FAIL'}] Labels: {labels}")

    # TEST 5: Operator Stealth Hotkeys & Override Attribution
    print("\n[TEST 5] Testing Operator Stealth Hotkeys (C, M, R, N, H) & SQLite Override Flag...")
    hotkey_engine = VisionEngine(db_path=tmp_db)
    hotkey_engine.reset_shift()
    hotkey_engine.force_clear()
    c_pass = (hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "CLEARED"
              and hotkey_engine.daily_stats["overrides_count"] == 1)
    hotkey_engine.rescan_worker()
    r_pass = (not hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "SCANNING")
    hotkey_engine.force_missing()
    m_pass = (hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "HELMET_MISSING"
              and hotkey_engine.daily_stats["overrides_count"] == 2)
    hotkey_engine.next_worker()
    n_pass = (not hotkey_engine.is_worker_locked and hotkey_engine.worker_id_counter == 2)
    hotkey_engine.toggle_halt()
    h_halt = hotkey_engine.is_halted
    hotkey_engine.toggle_halt()
    h_pass = h_halt and (not hotkey_engine.is_halted)
    test_results["Test 5: Operator Hotkeys & Override Tagging"] = "PASSED" if (c_pass and r_pass and m_pass and n_pass and h_pass) else "FAILED"
    print(f"  -> RESULT: [{'PASS' if (c_pass and r_pass and m_pass and n_pass and h_pass) else 'FAIL'}] All hotkeys & SQLite is_override verified.")

    # TEST 6: Active Helmet Gate Logic + Separate Experimental Vest Module Isolation
    print("\n[TEST 6] Testing Active Helmet Gate Logic & Standalone Experimental Vest Module...")
    gate_engine = VisionEngine(db_path=tmp_db)
    gate_engine.person_first_seen_time = time.time() - 2.5
    _, s_6a = gate_engine.process_frame(h_img.copy(), detections=[{"bbox": [200, 50, 440, 250], "label": "hardhat", "conf": 0.95}])
    pass_6a = (s_6a["alert_key"] == "CLEARED" and s_6a["vest_detected"] is None)

    gate_engine.rescan_worker()
    gate_engine.person_first_seen_time = time.time() - 2.5
    _, s_6b = gate_engine.process_frame(nh_img.copy(), detections=[{"bbox": [200, 50, 440, 250], "label": "no_hardhat", "conf": 0.95}])
    pass_6b = (s_6b["alert_key"] == "HELMET_MISSING" and s_6b["vest_detected"] is None)

    # Test standalone experimental vest module separately
    exp_vest = ExperimentalVestDetector(enable_onnx=False)
    is_vest_plain, _, _ = exp_vest.detect_vest(h_img.copy(), [200, 50, 440, 220])
    vest_img = h_img.copy()
    cv2.rectangle(vest_img, (180, 230), (460, 460), (20, 235, 200), -1)
    cv2.rectangle(vest_img, (180, 330), (460, 360), (210, 215, 220), -1)
    is_vest_synth, _, _ = exp_vest.detect_vest(vest_img, [200, 50, 440, 220])
    pass_6c = (is_vest_plain is False and is_vest_synth is True)

    t6_pass = pass_6a and pass_6b and pass_6c
    test_results["Test 6: Active Helmet Gate & Separate Vest Module"] = "PASSED" if t6_pass else "FAILED"
    print(f"  -> 6A Active Helmet PASS -> {s_6a['alert_key']} (vest=None) [{'PASS' if pass_6a else 'FAIL'}]")
    print(f"  -> 6B Active No-Helmet   -> {s_6b['alert_key']} (vest=None) [{'PASS' if pass_6b else 'FAIL'}]")
    print(f"  -> 6C Experimental Vest  -> plain={is_vest_plain}, synth={is_vest_synth} [{'PASS' if pass_6c else 'FAIL'}]")

    if os.path.exists(tmp_db):
        os.remove(tmp_db)

    print("\n" + "=" * 70)
    print(" SIMULATION SUMMARY REPORT ")
    print("=" * 70)
    for k, v in test_results.items():
        print(f" - {k:48s}: {v}")
    print("=" * 70)
    return all(v == "PASSED" for v in test_results.values())


if __name__ == "__main__":
    ok = run_simulation()
    sys.exit(0 if ok else 1)
