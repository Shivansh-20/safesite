"""
SafeSite AI — Standalone Experimental Safety Vest Module
NOTE: This module is intentionally SEPARATED from the active working gate-clearance
pipeline (vision_engine.py). The active kiosk enforces Helmet compliance only.
Safety Vest detection is maintained here for independent experimentation and future
integration once real-world vest imagery is collected into dataset/raw/vest/.
"""

import os
import logging
from typing import List, Tuple, Optional
import cv2
import numpy as np

logger = logging.getLogger("SafeSiteVestExperimental")


class ExperimentalVestDetector:
    """
    Standalone torso-anchored safety vest verifier.
    Supports:
      1. YOLOv8-Nano ONNX inference (416x416, [1, 6, 3549] output) when enabled
         after retraining on real vest data.
      2. High-visibility HSV colorimetric + retro-reflective silver-strip detector.
    """

    def __init__(self, onnx_path: Optional[str] = None, enable_onnx: bool = False):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.onnx_path = onnx_path or os.path.join(base_dir, "safesite_vest_yolov8n.onnx")
        self.enable_onnx = enable_onnx
        self.ort_session = None
        self.ort_input_name = None
        self.cv_net = None

        if self.enable_onnx and os.path.exists(self.onnx_path):
            self._load_onnx()

    def _load_onnx(self) -> None:
        try:
            import onnxruntime as ort
            self.ort_session = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
            self.ort_input_name = self.ort_session.get_inputs()[0].name
            logger.info(f"[ExperimentalVest] Loaded ONNX Runtime model: {self.onnx_path}")
        except Exception:
            try:
                self.cv_net = cv2.dnn.readNetFromONNX(self.onnx_path)
                logger.info(f"[ExperimentalVest] Loaded OpenCV DNN model: {self.onnx_path}")
            except Exception as e:
                logger.warning(f"[ExperimentalVest] Could not load vest ONNX: {e}")

    def _infer_onnx_416(self, frame: np.ndarray, conf_thresh: float = 0.50) -> Optional[Tuple[bool, float]]:
        """Proper 416x416 YOLOv8n ONNX tensor parsing (fixes earlier 224x224 shape mismatch)."""
        if self.ort_session is None and self.cv_net is None:
            return None

        blob = cv2.dnn.blobFromImage(frame, 1.0 / 255.0, (416, 416), swapRB=True, crop=False)
        if self.ort_session is not None:
            outputs = self.ort_session.run(None, {self.ort_input_name: blob})
        else:
            self.cv_net.setInput(blob)
            outputs = [self.cv_net.forward()]

        predictions = np.squeeze(outputs[0]).T  # (3549, 6): cx, cy, w, h, vest_conf, no_vest_conf
        best_vest = float(predictions[:, 4].max())
        best_no_vest = float(predictions[:, 5].max())
        if max(best_vest, best_no_vest) < conf_thresh:
            return None
        is_vest = best_vest >= best_no_vest
        return is_vest, round(max(best_vest, best_no_vest), 2)

    def detect_vest(self, frame: np.ndarray, head_bbox: List[int]) -> Tuple[bool, float, List[int]]:
        """
        Evaluates upper torso directly below head_bbox for a high-visibility safety vest.
        Returns: (is_vest, confidence, torso_bbox)
        """
        h, w, _ = frame.shape
        hx1, hy1, hx2, hy2 = head_bbox
        hw = max(20, hx2 - hx1)
        hcx = (hx1 + hx2) // 2

        torso_w = int(hw * 1.85)
        tx1 = max(0, int(hcx - torso_w // 2))
        tx2 = min(w, int(hcx + torso_w // 2))
        ty1 = min(h - 20, int(hy2 + hw * 0.12))
        ty2 = min(h, int(ty1 + hw * 1.5))
        torso_box = [tx1, ty1, tx2, ty2]

        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return False, 0.0, torso_box

        # Optional neural inference (disabled by default until real vest dataset is collected)
        if self.enable_onnx:
            onnx_res = self._infer_onnx_416(frame)
            if onnx_res is not None:
                return onnx_res[0], onnx_res[1], torso_box

        # Colorimetric + retro-reflective silver-strip heuristic
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        crop_total = max(1, crop.shape[0] * crop.shape[1])

        lime_mask = cv2.inRange(hsv, np.array([25, 80, 95]), np.array([45, 255, 255]))
        r_lime = cv2.countNonZero(lime_mask) / crop_total

        orange_mask = cv2.inRange(hsv, np.array([7, 110, 95]), np.array([20, 255, 255]))
        r_orange = cv2.countNonZero(orange_mask) / crop_total

        silver_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
        r_silver = cv2.countNonZero(silver_mask) / crop_total

        total_highvis = r_lime + r_orange
        if total_highvis >= 0.22 and r_silver >= 0.015:
            conf = round(min(0.98, 0.75 + total_highvis + r_silver * 2), 2)
            return True, conf, torso_box
        elif total_highvis >= 0.32:
            conf = round(min(0.96, 0.70 + total_highvis), 2)
            return True, conf, torso_box

        return False, 0.90, torso_box
