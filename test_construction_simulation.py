"""
SafeSite AI — Construction Site Environment Simulation & Stress Test Suite
Simulates realistic, adverse job site conditions:
1. Construction Equipment & Clutter (buckets, scaffolding, tools lying around)
2. Multi-Person Active Frame & "Slipping In" (Tailgating / background passerby)
3. Flickering Lights & Generator Power Dips (Illumination dynamics & debounce test)
4. Similar Item / False Positive Traps (Caps, gamchas, yellow buckets)
5. Operator Stealth Hotkeys & State Transitions (C/2, M/1, R, N, H)
"""

import os
import sys
import cv2
import time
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

def create_cluttered_background(bg_img):
    """Adds construction equipment: yellow buckets, tools, pipes, scaffolding bars."""
    cluttered = bg_img.copy()
    h, w, _ = cluttered.shape

    # 1. Yellow Plastic Bucket on floor (dome-like yellow object)
    bucket_center = (int(w * 0.8), int(h * 0.8))
    cv2.circle(cluttered, bucket_center, 40, (0, 215, 255), -1)
    cv2.rectangle(cluttered, (int(w * 0.75), int(h * 0.8)), (int(w * 0.85), int(h * 0.92)), (0, 180, 220), -1)

    # 2. Scaffolding steel pipes / bars
    cv2.line(cluttered, (int(w * 0.1), 0), (int(w * 0.1), h), (180, 180, 190), 8)
    cv2.line(cluttered, (int(w * 0.05), int(h * 0.4)), (int(w * 0.35), int(h * 0.4)), (160, 160, 170), 6)
    cv2.line(cluttered, (int(w * 0.05), int(h * 0.7)), (int(w * 0.35), int(h * 0.7)), (160, 160, 170), 6)

    # 3. Orange traffic cone / tool box
    pts = np.array([[int(w * 0.18), int(h * 0.88)], [int(w * 0.22), int(h * 0.72)], [int(w * 0.26), int(h * 0.88)]], np.int32)
    cv2.fillPoly(cluttered, [pts], (20, 120, 255))

    return cluttered

def create_multi_person_frame(fg_img, bg_person_img, bg_has_helmet=True):
    """
    Composites two workers into a single frame:
    - Primary Foreground Worker (standing front and center at kiosk)
    - Background Worker (smaller, standing offset in background queue / slipping in)
    """
    h, w, _ = fg_img.shape
    composite = fg_img.copy()

    # Scale background person down to 45% (to simulate distance in queue)
    bg_scaled = cv2.resize(bg_person_img, (int(w * 0.45), int(h * 0.45)))
    bh, bw, _ = bg_scaled.shape

    # Position background person in the background corridor / queue (right side)
    pos_x = int(w * 0.68)
    pos_y = int(h * 0.15)

    # Ensure bounds stay strictly within composite frame
    bw = min(bw, w - pos_x)
    bh = min(bh, h - pos_y)
    bg_cropped = bg_scaled[:bh, :bw]

    # Blend background person into frame
    roi = composite[pos_y:pos_y + bh, pos_x:pos_x + bw]
    alpha = 0.88
    blended = cv2.addWeighted(bg_cropped, alpha, roi, 1.0 - alpha, 0)
    composite[pos_y:pos_y + bh, pos_x:pos_x + bw] = blended

    return composite

def run_simulation():
    print("=" * 70)
    print(" SAFESITE AI — CONSTRUCTION SITE SIMULATION & STRESS TEST SUITE ")
    print("=" * 70)

    engine = VisionEngine()
    print(f"[*] Engine Initialized. Custom ONNX Loaded: {engine.use_onnx}")

    # Load baseline assets
    helmet_dir = os.path.join(BASE_DIR, "dataset", "raw", "helmet")
    no_helmet_dir = os.path.join(BASE_DIR, "dataset", "raw", "no_helmet")
    bg_dir = os.path.join(BASE_DIR, "dataset", "raw", "background")

    h_img = cv2.imread(os.path.join(helmet_dir, os.listdir(helmet_dir)[0]))
    nh_img = cv2.imread(os.path.join(no_helmet_dir, os.listdir(no_helmet_dir)[0]))
    bg_img = cv2.imread(os.path.join(bg_dir, os.listdir(bg_dir)[0]))

    test_results = {}

    # -------------------------------------------------------------------------
    # TEST 1: Equipment & Clutter Lying Around (Zero Human Presence)
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Simulating Cluttered Job Site with Equipment (No Worker)...")
    cluttered_bg = create_cluttered_background(bg_img)
    _, status = engine.process_frame(cluttered_bg)
    
    print(f"  -> State Text: {status['state_text']}")
    print(f"  -> Alert Key:  {status['alert_key']}")
    print(f"  -> Locked:     {status['is_locked']}")
    t1_pass = (status['alert_key'] == 'WAITING' and not status['is_locked'])
    test_results["Test 1: Clutter & Equipment Immunity"] = "PASSED" if t1_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t1_pass else 'FAIL'}] Clutter safely ignored, no false worker trigger.")

    # -------------------------------------------------------------------------
    # TEST 2: Multi-Person Frame & Slipping In
    # -------------------------------------------------------------------------
    print("\n[TEST 2A] Multi-Person: Foreground Worker NO-HELMET + Background Worker WITH HELMET...")
    multi_frame_tailgate = create_multi_person_frame(fg_img=nh_img, bg_person_img=h_img, bg_has_helmet=True)
    dets_tailgate = engine.detect_ppe_opencv(multi_frame_tailgate)
    print(f"  -> Detected Objects: {[d['label'] + ' (' + str(d['conf']) + ')' for d in dets_tailgate]}")
    
    # Evaluate frame through state machine
    _, status_tailgate = engine.process_frame(multi_frame_tailgate, detections=dets_tailgate)
    print(f"  -> State Text: {status_tailgate['state_text']}")
    print(f"  -> Helmet Detected: {status_tailgate['helmet_detected']}")

    print("\n[TEST 2B] Multi-Person: Foreground Worker WITH HELMET + Background Worker NO-HELMET...")
    multi_frame_passerby = create_multi_person_frame(fg_img=h_img, bg_person_img=nh_img, bg_has_helmet=False)
    dets_passerby = engine.detect_ppe_opencv(multi_frame_passerby)
    print(f"  -> Detected Objects: {[d['label'] + ' (' + str(d['conf']) + ')' for d in dets_passerby]}")
    _, status_passerby = engine.process_frame(multi_frame_passerby, detections=dets_passerby)
    print(f"  -> State Text: {status_passerby['state_text']}")
    print(f"  -> Helmet Detected: {status_passerby['helmet_detected']}")
    t2_pass = (status_tailgate['helmet_detected'] is False and status_passerby['helmet_detected'] is True)
    test_results["Test 2: Multi-Person Foreground Worker Locking"] = "PASSED" if t2_pass else "FAILED"

    # -------------------------------------------------------------------------
    # TEST 3: Flickering Lights & Illumination Dynamics
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Simulating Generator Voltage Drops & Flickering Lights...")
    flicker_engine = VisionEngine()
    now = time.time()
    
    # Frame 1: Normal lighting
    frame_normal = h_img.copy()
    _, s1 = flicker_engine.process_frame(frame_normal)
    
    # Frame 2: Sudden darkness (lux drops 70% for 1 frame)
    frame_dim = np.clip(h_img.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    time.sleep(0.05)
    _, s2 = flicker_engine.process_frame(frame_dim)

    # Frame 3: Normal lighting returns
    time.sleep(0.05)
    _, s3 = flicker_engine.process_frame(frame_normal)

    print(f"  -> Frame 1 State: {s1['alert_key']}")
    print(f"  -> Frame 2 (Dim Dip) State: {s2['alert_key']}")
    print(f"  -> Frame 3 (Restored) State: {s3['alert_key']}")
    t3_pass = (s3['alert_key'] == 'SCANNING' and flicker_engine.person_first_seen_time is not None)
    test_results["Test 3: Flickering Light Grace Debounce"] = "PASSED" if t3_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t3_pass else 'FAIL'}] 0.45s grace debounce absorbed flicker without timer reset.")

    # -------------------------------------------------------------------------
    # TEST 4: Similar Item / Cap Rejection Test
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Testing Discrimination Against Caps and Soft Non-PPE Headwear...")
    no_helmet_engine = VisionEngine()
    cap_dets = no_helmet_engine.detect_ppe_opencv(nh_img)
    labels = [d['label'] for d in cap_dets]
    print(f"  -> Headwear Classification: {labels}")
    t4_pass = ("no_hardhat" in labels or "no_helmet" in labels) and ("hardhat" not in labels)
    test_results["Test 4: Cap & Soft Headwear Rejection"] = "PASSED" if t4_pass else "FAILED"
    print(f"  -> RESULT: [{'PASS' if t4_pass else 'FAIL'}] Baseball caps / cloth wraps strictly rejected.")

    # -------------------------------------------------------------------------
    # TEST 5: Operator Stealth Hotkeys & Override Controls
    # -------------------------------------------------------------------------
    print("\n[TEST 5] Testing Operator Stealth Hotkeys (C, M, R, N, H)...")
    hotkey_engine = VisionEngine()

    # 5A: Force Clear ('C' / '2' - for visitor / inspector entering)
    hotkey_engine.force_clear()
    c_pass = (hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "CLEARED" and hotkey_engine.daily_stats["cleared_count"] == 1)
    print(f"  -> Hotkey 'C' (Force Clear): [{'PASS' if c_pass else 'FAIL'}] Alert: {hotkey_engine.current_alert_key}")

    # 5B: Re-scan ('R')
    hotkey_engine.rescan_worker()
    r_pass = (not hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "SCANNING")
    print(f"  -> Hotkey 'R' (Re-scan Worker): [{'PASS' if r_pass else 'FAIL'}] State: {hotkey_engine.current_alert_key}")

    # 5C: Force Missing ('M' / '1' - for non-compliant entrant)
    hotkey_engine.force_missing()
    m_pass = (hotkey_engine.is_worker_locked and hotkey_engine.current_alert_key == "ALL_MISSING" and hotkey_engine.daily_stats["violations_count"] == 1)
    print(f"  -> Hotkey 'M' (Force Missing): [{'PASS' if m_pass else 'FAIL'}] Alert: {hotkey_engine.current_alert_key}")

    # 5D: Next Worker ('N' - resets for next person in line)
    hotkey_engine.next_worker()
    n_pass = (not hotkey_engine.is_worker_locked and hotkey_engine.worker_id_counter == 2 and hotkey_engine.current_alert_key == "WAITING")
    print(f"  -> Hotkey 'N' (Next Worker): [{'PASS' if n_pass else 'FAIL'}] Worker ID: #{hotkey_engine.worker_id_counter}")

    # 5E: Halt / Resume ('H' - pauses and releases webcam)
    hotkey_engine.toggle_halt()
    h_halt_pass = hotkey_engine.is_halted
    hotkey_engine.toggle_halt()
    h_resume_pass = not hotkey_engine.is_halted
    h_pass = h_halt_pass and h_resume_pass
    print(f"  -> Hotkey 'H' (Halt & Resume): [{'PASS' if h_pass else 'FAIL'}]")

    test_results["Test 5: Operator Hotkeys & Overrides"] = "PASSED" if (c_pass and r_pass and m_pass and n_pass and h_pass) else "FAILED"

    # -------------------------------------------------------------------------
    # TEST 6: Strict "AND" Gate Clearance Logic (Helmet AND Vest)
    # -------------------------------------------------------------------------
    print("\n[TEST 6] Testing Strict 'AND' Gate Logic (Helmet AND Vest)...")
    and_engine = VisionEngine()

    # 6A: Helmet Present, Vest Missing -> VEST_MISSING (Access Denied)
    and_engine.person_first_seen_time = time.time() - 2.5
    and_engine.helmet_detected = True
    and_engine.vest_detected = False
    # Trigger locked decision
    _, s_6a = and_engine.process_frame(h_img, detections=[{"bbox": [200, 50, 440, 250], "label": "hardhat", "conf": 0.95}])
    pass_6a = (and_engine.current_alert_key == "VEST_MISSING")
    print(f"  -> 6A: Helmet ONLY (No Vest) -> Alert: {and_engine.current_alert_key} [{'PASS' if pass_6a else 'FAIL'}]")

    # 6B: Vest Present, Helmet Missing -> HELMET_MISSING (Access Denied)
    and_engine.rescan_worker()
    and_engine.person_first_seen_time = time.time() - 2.5
    and_engine.helmet_detected = False
    and_engine.vest_detected = True
    # Trigger locked decision
    # Synthesize vest onto no-helmet image
    nh_vest_img = h_img.copy()
    cv2.rectangle(nh_vest_img, (180, 220), (460, 450), (20, 235, 200), -1) # Lime vest
    cv2.rectangle(nh_vest_img, (180, 320), (460, 350), (210, 215, 220), -1) # Silver strip
    _, s_6b = and_engine.process_frame(nh_vest_img, detections=[{"bbox": [200, 50, 440, 250], "label": "no_hardhat", "conf": 0.95}])
    pass_6b = (and_engine.current_alert_key == "HELMET_MISSING")
    print(f"  -> 6B: Vest ONLY (No Helmet) -> Alert: {and_engine.current_alert_key} [{'PASS' if pass_6b else 'FAIL'}]")

    # 6C: Both Helmet AND Vest Present -> CLEARED (Access Granted!)
    and_engine.rescan_worker()
    and_engine.person_first_seen_time = time.time() - 2.5
    h_vest_img = h_img.copy()
    cv2.rectangle(h_vest_img, (180, 220), (460, 450), (20, 235, 200), -1) # Lime vest
    cv2.rectangle(h_vest_img, (180, 320), (460, 350), (210, 215, 220), -1) # Silver strip
    _, s_6c = and_engine.process_frame(h_vest_img, detections=[{"bbox": [200, 50, 440, 250], "label": "hardhat", "conf": 0.95}])
    pass_6c = (and_engine.current_alert_key == "CLEARED" and and_engine.is_worker_locked)
    print(f"  -> 6C: BOTH Helmet & Vest -> Alert: {and_engine.current_alert_key} [{'PASS' if pass_6c else 'FAIL'}] Gate Unlocked!")

    # 6D: Neither Present -> ALL_MISSING (Access Denied)
    and_engine.rescan_worker()
    and_engine.person_first_seen_time = time.time() - 2.5
    _, s_6d = and_engine.process_frame(nh_img, detections=[{"bbox": [200, 50, 440, 250], "label": "no_hardhat", "conf": 0.95}])
    pass_6d = (and_engine.current_alert_key == "ALL_MISSING" and and_engine.is_worker_locked)
    print(f"  -> 6D: Neither Present -> Alert: {and_engine.current_alert_key} [{'PASS' if pass_6d else 'FAIL'}]")

    test_results["Test 6: Strict 'AND' Gate Logic"] = "PASSED" if (pass_6a and pass_6b and pass_6c and pass_6d) else "FAILED"

    print("\n" + "=" * 70)
    print(" SIMULATION SUMMARY REPORT ")
    print("=" * 70)
    for test_name, res in test_results.items():
        print(f" - {test_name:<45}: {res}")
    print("=" * 70)

if __name__ == "__main__":
    run_simulation()
