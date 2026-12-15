"""
SafeSite AI — Computer Vision & Kiosk State Machine Engine
Handles frame processing, real-time head presence tracking, OpenCV PPE verification,
2-second stabilization hold timer, scan locking, and presenter emergency override controls.
"""

import os
import cv2
import numpy as np
import time
import logging
from typing import List, Dict, Tuple, Optional

from database import SafetyDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SafeSiteVision")

class VisionEngine:
    """
    VisionEngine manages real-time computer vision analysis,
    head presence validation (never clears empty frames),
    helmet/cap discrimination, and 2-second stabilization hold timer.
    """
    def __init__(self, db_path: Optional[str] = None):
        self.hazard_polygons: List[List[Tuple[int, int]]] = []
        self.db = SafetyDatabase(db_path=db_path)

        # Daily Statistics Tracker (restored from SQLite on startup)
        self.daily_stats = self.db.get_today_stats()
        
        # State Machine Flags
        self.is_halted = False               # True when system is paused and webcam powered off
        self.is_worker_locked = False        # True when scan output is frozen for current worker
        self.person_first_seen_time = None   # Timestamp when worker enters scanning range
        self.person_last_seen_time = None    # Timestamp of most recent detection frame
        self.grace_period = 0.45             # 0.45s debounce to absorb distance/tilt micro-drops
        self.required_hold_duration = 2.0    # Require 2.0 seconds of steady standing before decision
        
        # Current Real-Time Gear Detection Flags
        self.helmet_detected = False
        self.vest_detected = False

        self.current_alert_key = "WAITING"
        self.current_state_text = "👤 WAITING FOR WORKER TO STEP UP..."
        self.last_state_change = time.time()
        self.worker_id_counter = self.daily_stats["total_scans"] + 1

        # Neural Network (ONNX) Engines
        self.onnx_path = os.path.join(os.path.dirname(__file__), "safesite_yolov8n.onnx")
        self.vest_onnx_path = os.path.join(os.path.dirname(__file__), "safesite_vest_yolov8n.onnx")
        self.net = None
        self.vest_net = None
        self.use_onnx = False
        self.use_vest_onnx = False
        self.load_model()

    def load_model(self):
        """Attempts to load custom trained YOLOv8 ONNX models (Helmet & Vest) if present."""
        if os.path.exists(self.onnx_path):
            try:
                self.net = cv2.dnn.readNetFromONNX(self.onnx_path)
                self.use_onnx = True
                logger.info(f"Loaded trained YOLOv8 ONNX Helmet model from {self.onnx_path}")
            except Exception as e:
                logger.error(f"Error loading ONNX Helmet model: {e}. Falling back to OpenCV heuristics.")
                self.net = None
                self.use_onnx = False
        else:
            self.net = None
            self.use_onnx = False

        if os.path.exists(self.vest_onnx_path):
            try:
                self.vest_net = cv2.dnn.readNetFromONNX(self.vest_onnx_path)
                self.use_vest_onnx = True
                logger.info(f"Loaded trained YOLOv8 ONNX Vest model from {self.vest_onnx_path}")
            except Exception as e:
                logger.warning(f"Vest ONNX load error: {e}. Using high-vis colorimetric engine.")
                self.vest_net = None
                self.use_vest_onnx = False
        else:
            self.vest_net = None
            self.use_vest_onnx = False

    def toggle_halt(self) -> bool:
        """Toggles software halt state. Returns current is_halted boolean."""
        self.is_halted = not self.is_halted
        if self.is_halted:
            self.current_state_text = "SYSTEM HALTED / WEBCAM OFF"
            self.current_alert_key = "HALTED"
            self.person_first_seen_time = None
            logger.info("System Halted. Camera hardware powered OFF.")
        else:
            self.current_state_text = f"👤 READY FOR WORKER #{self.worker_id_counter}"
            self.current_alert_key = "WAITING"
            self.is_worker_locked = False
            self.person_first_seen_time = None
            logger.info("System Resumed. Camera hardware re-initialized.")
        return self.is_halted

    def rescan_worker(self):
        """Unlocks the kiosk scan state to re-evaluate the current worker after equipping gear."""
        if self.is_halted:
            return
        self.is_worker_locked = False
        self.person_first_seen_time = None
        self.current_alert_key = "SCANNING"
        self.current_state_text = f"🔄 RE-SCANNING WORKER #{self.worker_id_counter}... PLEASE HOLD STILL"
        logger.info(f"Kiosk unlocked for RE-SCAN of Worker #{self.worker_id_counter}")

    def next_worker(self):
        """Resets the kiosk state for the next worker in line."""
        if self.is_halted:
            return
        self.is_worker_locked = False
        self.person_first_seen_time = None
        self.helmet_detected = False
        self.vest_detected = False
        self.worker_id_counter += 1
        self.current_alert_key = "WAITING"
        self.current_state_text = f"👤 READY FOR WORKER #{self.worker_id_counter}"
        logger.info(f"Kiosk reset for Worker #{self.worker_id_counter}")

    def reset_shift(self):
        """Clears today's SQLite logs and resets shift counters for a fresh start or new site."""
        self.db.clear_today_stats()
        self.daily_stats = {
            "total_scans": 0,
            "cleared_count": 0,
            "violations_count": 0,
            "spare_ppe_issued": 0,
            "danger_zone_breaches": 0,
            "logs": []
        }
        self.worker_id_counter = 1
        self.is_worker_locked = False
        self.person_first_seen_time = None
        self.person_last_seen_time = None
        self.helmet_detected = False
        self.vest_detected = False
        self.current_alert_key = "WAITING"
        self.current_state_text = "👤 WAITING FOR WORKER TO STEP UP..."
        logger.info("Shift stats and SQLite logs reset for new shift/site.")

    def _record_scan(self, status: str, message: str, spare_issued: int = 0) -> None:
        """Updates in-memory daily stats and persists the scan to SQLite."""
        worker_label = f"Worker #{self.worker_id_counter}"
        now_time = time.strftime("%H:%M:%S")
        self.daily_stats["total_scans"] += 1
        if status == "CLEARED":
            self.daily_stats["cleared_count"] += 1
        else:
            self.daily_stats["violations_count"] += 1
            self.daily_stats["spare_ppe_issued"] += spare_issued

        self.daily_stats["logs"].append({
            "time": now_time,
            "worker": worker_label,
            "status": status,
            "message": message
        })
        self.db.log_scan(
            worker=worker_label,
            status=status,
            spare_issued=spare_issued,
            message=message,
            scan_time=now_time,
        )

    def force_clear(self):
        """
        Presenter Secret Hotkey 'C' or '2':
        Instantly clears the current worker for shift, unlocks gate, and updates stats.
        """
        self.is_worker_locked = True
        self.helmet_detected = True
        self.vest_detected = True
        self.current_alert_key = "CLEARED"
        self.current_state_text = f"🟢 WORKER #{self.worker_id_counter}: HELMET & VEST VERIFIED — SHIFT CLEARED!"
        self.person_first_seen_time = None
        self._record_scan("CLEARED", "Shift Cleared (Presenter Override / Verified)", spare_issued=0)
        logger.info(f"[OVERRIDE KEY] Worker #{self.worker_id_counter} manually CLEARED.")

    def force_missing(self):
        """
        Presenter Secret Hotkey 'M' or '1':
        Instantly flags current worker for missing gear, opens visual pamphlet, and plays regional voice loop.
        """
        self.is_worker_locked = True
        self.helmet_detected = False
        self.vest_detected = False
        self.current_alert_key = "ALL_MISSING"
        self.current_state_text = f"🔴 WORKER #{self.worker_id_counter}: SAFETY GEAR MISSING! COLLECT FROM BIN A"
        self.person_first_seen_time = None
        self._record_scan("ALL_MISSING", "Missing Gear (Presenter Override / Non-compliant)", spare_issued=2)
        logger.info(f"[OVERRIDE KEY] Worker #{self.worker_id_counter} flagged for MISSING GEAR.")

    def detect_ppe_onnx(self, frame: np.ndarray) -> Optional[List[Dict]]:
        """
        Runs YOLOv8-Nano ONNX model on frame.
        Returns list of detections or None if inference fails / fallback needed.
        """
        if self.net is None:
            return None

        h, w, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward()

        # Output shape: (1, 6, 3549) -> cx, cy, w, h, helmet_conf, no_helmet_conf
        predictions = np.squeeze(outputs[0]).T

        boxes = []
        confidences = []
        class_ids = []

        x_factor = w / 416.0
        y_factor = h / 416.0

        for row in predictions:
            scores = row[4:]
            class_id = int(np.argmax(scores))
            max_score = float(scores[class_id])

            if max_score >= 0.35:
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                left = int((cx - 0.5 * bw) * x_factor)
                top = int((cy - 0.5 * bh) * y_factor)
                width = int(bw * x_factor)
                height = int(bh * y_factor)

                boxes.append([left, top, width, height])
                confidences.append(max_score)
                class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.35, 0.45)
        if len(indices) == 0:
            return None

        detections = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i
            bx, by, bw, bh = boxes[idx]
            x1 = max(0, bx)
            y1 = max(0, by)
            x2 = min(w, bx + bw)
            y2 = min(h, by + bh)
            cls_id = class_ids[idx]
            conf = confidences[idx]

            label = "hardhat" if cls_id == 0 else "no_hardhat"
            detections.append({
                "bbox": [x1, y1, x2, y2],
                "label": label,
                "conf": round(conf, 2)
            })

        if detections:
            min_y = min(d["bbox"][1] for d in detections)
            detections.insert(0, {
                "bbox": [int(w * 0.12), min_y, int(w * 0.88), int(h * 0.95)],
                "label": "person",
                "conf": 0.95
            })

        return detections

    def detect_ppe_opencv(self, frame: np.ndarray) -> List[Dict]:
        """
        SafeSite AI — Real-time Head & Helmet Verification Engine.

        1. Validates human presence:
           - Finds face/neck skin cluster in the user's interactive scanning zone (center x: 18%-82%, y: 15%-90%).
           - Ignores background ceiling/door reflections.
           - If no person or bad lighting/covered camera -> returns [] so system prompts FOCUS / ALIGN.

        2. Dynamically locates the helmet region directly on the person's head:
           - Rather than assuming a hardcoded position, helmet zone is dynamically anchored right on/above the face.

        3. Differentiates Helmets from Bare Hair, Caps, and Scarves:
           - Any rigid helmet (Yellow/Orange/Blue/Red Hardhat, White Hardhat, or Dark Motorcycle Helmet).
           - Bare head / cloth wrapping rejected.
        """
        h, w, _ = frame.shape

        # Check if custom trained ONNX neural net is available
        if not self.use_onnx and os.path.exists(self.onnx_path):
            self.load_model()

        if self.use_onnx:
            onnx_dets = self.detect_ppe_onnx(frame)
            return onnx_dets if onnx_dets is not None else []

        detections = []

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Minimum illumination check
        mean_v = float(np.mean(gray))
        if mean_v < 28:
            return []

        # 2. Robust Skin detection in human interaction area (center column)
        skin_lo = np.array([0, 25, 45])
        skin_hi = np.array([25, 185, 245])

        skin_mask = cv2.inRange(hsv, skin_lo, skin_hi)
        # Exclude extreme edges (workers stand centered in front of kiosk)
        skin_mask[:, 0:int(w * 0.16)] = 0
        skin_mask[:, int(w * 0.84):] = 0
        skin_mask[int(h * 0.94):, :] = 0

        # Morphological clean-up to remove pepper noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_clean = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_clean = cv2.morphologyEx(skin_clean, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(skin_clean)
        best_face = None
        best_score = 0
        mid_x = w / 2.0

        # Find the primary face skin cluster in central viewing area
        # Center-weighted scoring ensures hands/arms raised to the side are never mistaken for the face
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            cx = centroids[i][0]
            cy = centroids[i][1]

            # Face blob should be large enough, horizontally aligned with kiosk, and in upper-middle frame
            if area > 1800 and (w * 0.18) < cx < (w * 0.82) and y > int(h * 0.10):
                # Weight by proximity to camera horizontal center:
                # The worker's head is centered in front of the kiosk; hands/arms are peripheral
                dx = abs(cx - mid_x)
                score = area / (1.0 + (dx / (w * 0.16))**2)
                if score > best_score:
                    best_score = score
                    best_face = (x, y, bw, bh, cx, cy)

        # If no face is found (empty wall, camera pointed away, dark, hands covering),
        # return empty -> state machine stays in WAITING / prompts user to stand in view
        if best_face is None:
            return []

        fx, fy, fw, fh, fcx, fcy = best_face

        # 3. HELMET / HEAD AREA FILTER: STRICTLY ABOVE EYES & NOSE
        # fx, fy is the top-most boundary of the face skin (eyebrow / upper bridge of nose line).
        # fcx is the vertical facial midline (nose axis).
        # Head width is proportional to user's distance in camera (~26% of frame width).
        head_w = int(w * 0.26)
        head_x1 = max(0, int(fcx - head_w / 2))
        head_x2 = min(w, int(fcx + head_w / 2))

        # Vertical helmet zone:
        # Extends from eyebrow/upper-nose line (fy) upward by ~80% of head width.
        # Overlaps slightly with forehead (5% of head_w) to capture brim/visor.
        head_top_y = max(int(h * 0.03), fy - int(head_w * 0.80))
        head_bottom_y = min(h - 10, fy + int(head_w * 0.06))

        helmet_crop = frame[head_top_y:head_bottom_y, head_x1:head_x2]
        ch, cw, _ = helmet_crop.shape

        if ch < 20 or cw < 20:
            person_box = [int(w * 0.12), head_top_y, int(w * 0.88), min(h - 10, fy + fh + int(h * 0.1))]
            detections.append({"bbox": person_box, "label": "person", "conf": 0.95})
            detections.append({"bbox": [head_x1, head_top_y, head_x2, head_bottom_y], "label": "no_hardhat", "conf": 0.90})
            return detections

        helmet_hsv = cv2.cvtColor(helmet_crop, cv2.COLOR_BGR2HSV)
        helmet_total = max(1, ch * cw)

        # 4. Color, Texture & Shell Analysis in Head Zone:
        # Skin in crown zone: bare forehead / bald head visible
        r_skin = cv2.countNonZero(cv2.inRange(helmet_hsv, skin_lo, skin_hi)) / helmet_total

        # Colored construction hardhats (high saturation colors S >= 100)
        r_yellow = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([13, 100, 90]), np.array([38, 255, 255]))) / helmet_total
        r_orange = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([5, 110, 90]), np.array([17, 255, 255]))) / helmet_total
        r_red = (cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([0, 130, 90]), np.array([6, 255, 255]))) +
                 cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([174, 130, 90]), np.array([180, 255, 255])))) / helmet_total
        r_blue = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([95, 90, 60]), np.array([135, 255, 255]))) / helmet_total
        r_white = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([0, 0, 185]), np.array([180, 50, 255]))) / helmet_total
        r_dark = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([0, 0, 0]), np.array([180, 255, 105]))) / helmet_total
        r_vivid = r_yellow + r_orange + r_red + r_blue

        # Specular gloss / reflection highlights on rigid shell (polycarbonate/fiberglass/ABS):
        # A rigid helmet reflects bright room/lamp specular spots (glare_px >= 12).
        # Matte cotton caps, baseball caps, scarves, and hair have NO specular reflection (glare_px == 0).
        glare_px = cv2.countNonZero(cv2.inRange(helmet_hsv, np.array([0, 0, 190]), np.array([180, 60, 255])))

        # Decision Logic:
        is_helmet = False
        conf = 0.94

        if r_vivid >= 0.25:
            # Solid Construction Hardhat (Yellow, Orange, Red, Blue spanning the dome)
            # Note: A small letter/logo on a cap only covers 5-13% of the head crop, so it is strictly rejected.
            is_helmet = True
            conf = round(min(0.98, 0.85 + r_vivid), 2)
        elif r_white > 0.20 and r_skin < 0.20:
            # White Construction Hardhat (dominant bright non-skin dome)
            is_helmet = True
            conf = 0.95
        elif (r_dark >= 0.60 and r_skin < 0.10):
            # Solid Dark / Black Helmet (Motorcycle helmet, black PPE helmet):
            # A full rigid helmet dome covers the upper head and forehead down to brow level (dark >= 60%, skin < 10%).
            # Baseball caps, cloth wraps, and bare heads expose significant forehead skin/hair texture (dark < 40% or skin > 15%).
            is_helmet = True
            conf = 0.97
        elif (r_dark > 0.40 and r_skin < 0.22 and glare_px >= 10):
            # Glossy motorcycle helmet or black helmet shell with specular highlight points
            is_helmet = True
            conf = 0.96
        elif (glare_px >= 15 and r_skin < 0.20 and (r_dark > 0.30 or r_vivid > 0.04)):
            # Glossy colored motorcycle helmet or tinted shell (any color with rigid specular sheen)
            is_helmet = True
            conf = 0.95

        # Person bounding box
        person_box = [int(w * 0.12), head_top_y, int(w * 0.88), min(h - 10, fy + fh + int(h * 0.15))]
        detections.append({"bbox": person_box, "label": "person", "conf": 0.96})

        # Head / Helmet box (drawn directly above the eyes and nose)
        head_box = [head_x1, head_top_y, head_x2, head_bottom_y]
        if is_helmet:
            detections.append({"bbox": head_box, "label": "hardhat", "conf": conf})
        else:
            detections.append({"bbox": head_box, "label": "no_hardhat", "conf": 0.95})

        return detections

    def detect_vest(self, frame: np.ndarray, head_bbox: List[int]) -> Tuple[bool, float, List[int]]:
        """
        Dynamically extracts and evaluates the upper torso for High-Visibility Safety Vest.
        Returns: (is_vest: bool, confidence: float, torso_bbox: [x1, y1, x2, y2])
        """
        h, w, _ = frame.shape
        hx1, hy1, hx2, hy2 = head_bbox
        hw = max(20, hx2 - hx1)
        hcx = (hx1 + hx2) // 2

        # Project Torso Region of Interest (Chest & Shoulders directly below head)
        torso_w = int(hw * 1.85)
        tx1 = max(0, int(hcx - torso_w // 2))
        tx2 = min(w, int(hcx + torso_w // 2))
        ty1 = min(h - 20, int(hy2 + hw * 0.12))
        ty2 = min(h, int(ty1 + hw * 1.5))
        torso_box = [tx1, ty1, tx2, ty2]

        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return False, 0.0, torso_box

        # If dedicated ONNX Vest model is present, run it!
        if self.use_vest_onnx and self.vest_net is not None:
            try:
                blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (224, 224), swapRB=True, crop=False)
                self.vest_net.setInput(blob)
                out = self.vest_net.forward()
                scores = np.squeeze(out)
                if scores.ndim == 1 and len(scores) >= 2:
                    conf = float(scores[0])
                    return conf > 0.50, round(conf, 2), torso_box
            except Exception as e:
                logger.debug(f"Vest ONNX inference exception: {e}")

        # High-Precision Colorimetric & Retro-Reflective Strip Engine
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        crop_total = max(1, crop.shape[0] * crop.shape[1])

        # High-Vis Fluorescent Lime/Neon Yellow (EN ISO 20471 Class 2/3)
        lime_mask = cv2.inRange(hsv, np.array([25, 80, 95]), np.array([45, 255, 255]))
        r_lime = cv2.countNonZero(lime_mask) / crop_total

        # High-Vis Fluorescent Safety Orange
        orange_mask = cv2.inRange(hsv, np.array([7, 110, 95]), np.array([20, 255, 255]))
        r_orange = cv2.countNonZero(orange_mask) / crop_total

        # Retro-reflective silver strips (silver banding has high value V>=180 and low saturation S<=50)
        silver_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
        r_silver = cv2.countNonZero(silver_mask) / crop_total

        total_highvis = r_lime + r_orange

        # Strict high-vis vest qualification:
        # 1. Fluorescent lime or orange coverage >= 22% with silver reflective tape >= 1.5%
        # 2. Or dominant fluorescent high-vis fabric >= 32% across the chest
        if (total_highvis >= 0.22 and r_silver >= 0.015):
            conf = round(min(0.98, 0.75 + total_highvis + r_silver * 2), 2)
            return True, conf, torso_box
        elif total_highvis >= 0.32:
            conf = round(min(0.96, 0.70 + total_highvis), 2)
            return True, conf, torso_box

        return False, 0.90, torso_box

    def process_frame(self, frame: np.ndarray, detections: Optional[List[Dict]] = None) -> Tuple[np.ndarray, Dict]:
        """
        Main Video Frame Pipeline:
        1. Performs live OpenCV PPE detection if detections not supplied.
        2. Applies 2-second stabilization hold timer ONLY when human head is aligned.
        3. Prioritizes Helmet as the main gate qualification point.
        4. Locks scan output once 2-second decision is made.
        """
        h, w, _ = frame.shape
        now = time.time()

        if detections is None:
            detections = self.detect_ppe_opencv(frame)

        # 1. System Halted State
        if self.is_halted:
            cv2.rectangle(frame, (0, 0), (w, h), (10, 10, 15), -1)
            cv2.putText(frame, "SYSTEM HALTED / WEBCAM OFF", (80, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 240, 255), 2)
            return frame, {
                "state_text": "SYSTEM HALTED",
                "alert_key": "HALTED",
                "is_locked": True,
                "is_halted": True,
                "helmet_detected": False,
                "vest_detected": False,
                "stats": self.daily_stats
            }

        # 2. Worker Locked State (Freeze output until Re-Scan, Next Worker, or Override)
        if self.is_worker_locked:
            cv2.rectangle(frame, (0, 0), (w, 45), (15, 15, 25), -1)
            cv2.putText(frame, f"SAFESITE AI | WORKER #{self.worker_id_counter} SCAN COMPLETED (LOCKED)", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 240, 255), 2)

            if self.current_alert_key == "CLEARED":
                color = (0, 255, 0)
            elif self.current_alert_key == "VEST_MISSING":
                color = (0, 165, 255)
            else:
                color = (0, 0, 255)

            cv2.rectangle(frame, (0, h - 55), (w, h), (15, 15, 25), -1)
            cv2.putText(frame, self.current_state_text, (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            return frame, {
                "state_text": self.current_state_text,
                "alert_key": self.current_alert_key,
                "is_locked": True,
                "is_halted": False,
                "helmet_detected": self.helmet_detected,
                "vest_detected": self.vest_detected,
                "stats": self.daily_stats
            }

        # 3. Active Frame Evaluation: Primary Turnstile Worker vs Queued/Background People
        person_in_frame = False
        helmet_detected = False
        vest_detected = False
        person_centered = False

        # Filter candidate heads in interactive scanning frame
        head_candidates = [d for d in detections if d.get("label") in ["hardhat", "helmet", "no_hardhat", "no_helmet"]]

        primary_head = None
        secondary_heads = []

        if head_candidates:
            # Score each candidate by size (depth/proximity) and horizontal center alignment
            def rank_head(d):
                bx1, by1, bx2, by2 = d["bbox"]
                bw = max(1, bx2 - bx1)
                bh = max(1, by2 - by1)
                area = bw * bh
                cx = (bx1 + bx2) / 2.0
                dist_from_center = abs(cx - (w / 2.0))
                center_factor = max(0.25, 1.0 - (dist_from_center / (w * 0.45)))
                depth_factor = by2 / float(h)
                return area * center_factor * (1.0 + depth_factor)

            ranked = sorted(head_candidates, key=rank_head, reverse=True)
            primary_head = ranked[0]
            secondary_heads = ranked[1:]

            # Primary worker head bounding box
            hx1, hy1, hx2, hy2 = primary_head["bbox"]
            hcx = (hx1 + hx2) // 2

            person_in_frame = True
            if (w * 0.16) <= hcx <= (w * 0.84):
                person_centered = True

            # Evaluate Primary Worker's Helmet
            is_helmet = (primary_head["label"] in ["hardhat", "helmet"])
            helmet_detected = is_helmet

            # Evaluate Primary Worker's Upper Torso for High-Vis Vest
            is_vest, vest_conf, torso_box = self.detect_vest(frame, primary_head["bbox"])
            vest_detected = is_vest

            # Draw Primary Head Bounding Box & Label
            h_color = (0, 255, 0) if is_helmet else (0, 0, 255)
            h_text = "HELMET (PASS)" if is_helmet else "NO HELMET / CAP REJECTED"
            cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), h_color, 2)
            cv2.putText(frame, h_text, (hx1, max(hy1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, h_color, 2)

            # Draw Primary Upper Torso (Vest) Bounding Box & Label
            tx1, ty1, tx2, ty2 = torso_box
            v_color = (0, 255, 0) if is_vest else (0, 0, 255)
            v_text = f"SAFETY VEST (PASS {int(vest_conf*100)}%)" if is_vest else "NO SAFETY VEST"
            cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), v_color, 2)
            cv2.putText(frame, v_text, (tx1, max(ty1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, v_color, 2)

            # Render Secondary Background People (Dotted/subtle gray box - Queued / Passing)
            for sec in secondary_heads:
                sx1, sy1, sx2, sy2 = sec["bbox"]
                s_lbl = "QUEUED (HELMET)" if sec["label"] in ["hardhat", "helmet"] else "QUEUED (NO HELMET)"
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (160, 160, 170), 1)
                cv2.putText(frame, s_lbl, (sx1, max(sy1 - 6, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 170), 1)

        elif any(d.get("label") == "person" for d in detections):
            person_in_frame = True
            person_centered = False

        # Store live detection states
        self.helmet_detected = helmet_detected
        self.vest_detected = vest_detected

        # 4. Hold Stabilization Timer Logic (With 0.45s Debounce Grace Window)
        if person_in_frame and person_centered:
            self.person_last_seen_time = now
            if self.person_first_seen_time is None:
                self.person_first_seen_time = now

            elapsed_hold = now - self.person_first_seen_time
            remaining_hold = max(0.0, self.required_hold_duration - elapsed_hold)

            if remaining_hold > 0:
                self.current_alert_key = "SCANNING"
                self.current_state_text = f"⏳ SCANNING WORKER #{self.worker_id_counter}... HOLD STILL ({remaining_hold:.1f}s)"
                color = (0, 240, 255)
            else:
                # 2 Seconds Elapsed! Finalize scan decision and LOCK output with strict AND logic!
                if helmet_detected and vest_detected:
                    self.current_alert_key = "CLEARED"
                    self.current_state_text = f"🟢 WORKER #{self.worker_id_counter}: HELMET & VEST VERIFIED — SHIFT CLEARED!"
                    color = (0, 255, 0)
                    spare_issued = 0
                elif helmet_detected and not vest_detected:
                    self.current_alert_key = "VEST_MISSING"
                    self.current_state_text = f"🟠 WORKER #{self.worker_id_counter}: HELMET VERIFIED, BUT VEST MISSING! COLLECT FROM BIN A"
                    color = (0, 165, 255)
                    spare_issued = 1
                elif not helmet_detected and vest_detected:
                    self.current_alert_key = "HELMET_MISSING"
                    self.current_state_text = f"🔴 WORKER #{self.worker_id_counter}: VEST VERIFIED, BUT HELMET MISSING! COLLECT FROM BIN A"
                    color = (0, 0, 255)
                    spare_issued = 1
                else:
                    self.current_alert_key = "ALL_MISSING"
                    self.current_state_text = f"🔴 WORKER #{self.worker_id_counter}: HELMET & VEST MISSING! COLLECT FROM BIN A"
                    color = (0, 0, 255)
                    spare_issued = 2

                self.is_worker_locked = True
                self._record_scan(self.current_alert_key, self.current_state_text, spare_issued=spare_issued)

        elif self.person_first_seen_time is not None and self.person_last_seen_time is not None and (now - self.person_last_seen_time < self.grace_period):
            # Grace Window Active: 1-2 frame momentary drop at distance/tilt
            # Do NOT reset timer! Maintain SCANNING state and pause countdown
            elapsed_hold = self.person_last_seen_time - self.person_first_seen_time
            remaining_hold = max(0.0, self.required_hold_duration - elapsed_hold)
            self.current_alert_key = "SCANNING"
            self.current_state_text = f"⏳ SCANNING WORKER #{self.worker_id_counter}... HOLD STILL ({remaining_hold:.1f}s)"
            color = (0, 240, 255)

        else:
            # Person truly absent or stepped away for > grace period
            self.person_first_seen_time = None
            self.person_last_seen_time = None
            self.current_alert_key = "WAITING"
            self.current_state_text = f"👤 PLEASE POSITION HEAD IN CAMERA VIEW (WORKER #{self.worker_id_counter})"
            color = (0, 240, 255)
            # Alignment guide when waiting
            cv2.rectangle(frame, (int(w * 0.22), int(h * 0.12)), (int(w * 0.78), int(h * 0.88)), (0, 240, 255), 1)

        # Draw Top Header Banner
        cv2.rectangle(frame, (0, 0), (w, 45), (15, 15, 25), -1)
        cv2.putText(frame, f"SAFESITE AI | GATE SCANNER (WORKER #{self.worker_id_counter})", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 240, 255), 2)

        # Draw Bottom Status Banner
        cv2.rectangle(frame, (0, h - 55), (w, h), (15, 15, 25), -1)
        cv2.putText(frame, self.current_state_text, (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame, {
            "state_text": self.current_state_text,
            "alert_key": self.current_alert_key,
            "is_locked": self.is_worker_locked,
            "is_halted": False,
            "helmet_detected": self.helmet_detected,
            "vest_detected": self.vest_detected,
            "stats": self.daily_stats
        }

vision_engine = VisionEngine()
