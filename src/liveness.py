"""
src/liveness.py — Liveness detection module

Used by recognize.py to detect spoofing attempts (photo/video attacks)
based on frame motion, eye blink, and temporal activity.
"""

import cv2
import numpy as np
import face_recognition
from collections import deque


class LivenessDetector:
    def __init__(
        self,
        motion_buffer=25,
        motion_threshold=12.0,
        blink_ear_threshold=0.20,
        blink_min_count=1,
        motion_img_size=100
    ):
        """
        Initialize liveness detector parameters.
        """
        self.motion_buffer = deque(maxlen=motion_buffer)
        self.motion_threshold = motion_threshold
        self.blink_ear_threshold = blink_ear_threshold
        self.blink_min_count = blink_min_count
        self.motion_img_size = motion_img_size
        self.blink_count = 0
        self.motion_detected = False

    # ==================================================
    # Core utilities
    # ==================================================
    def _resize_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.motion_img_size, self.motion_img_size))
        return gray

    def _mean_abs_diff(self, a, b):
        return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))

    # ==================================================
    # Eye Aspect Ratio (for blink detection)
    # ==================================================
    def _eye_ear(self, landmarks, left=True):
        try:
            eye = landmarks["left_eye"] if left else landmarks["right_eye"]
            p2, p6 = np.array(eye[1]), np.array(eye[5])
            p3, p5 = np.array(eye[2]), np.array(eye[4])
            p1, p4 = np.array(eye[0]), np.array(eye[3])
            vert = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / 2.0
            horiz = np.linalg.norm(p1 - p4)
            if horiz == 0:
                return None
            return vert / horiz
        except Exception:
            return None

    # ==================================================
    # Liveness analysis
    # ==================================================
    def analyze_frame(self, frame, face_location):
        """
        Analyze one frame to update motion and blink states.
        """
        if frame is None or face_location is None:
            return

        # Crop and resize
        top, right, bottom, left = face_location
        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            return

        # --- Motion Detection ---
        gray = self._resize_gray(crop)
        if len(self.motion_buffer) >= 1:
            diff = self._mean_abs_diff(self.motion_buffer[0], gray)
            if diff >= self.motion_threshold:
                self.motion_detected = True
        self.motion_buffer.append(gray)

        # --- Blink Detection ---
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lms = face_recognition.face_landmarks(rgb, [face_location])
            if lms:
                lm = lms[0]
                left_ear = self._eye_ear(lm, left=True)
                right_ear = self._eye_ear(lm, left=False)
                if (left_ear and left_ear < self.blink_ear_threshold) or \
                   (right_ear and right_ear < self.blink_ear_threshold):
                    self.blink_count += 1
        except Exception:
            pass

    # ==================================================
    # Final verification
    # ==================================================
    def is_live(self):
        """
        Decide if the detected person is live or spoof.
        Returns True if live, False if spoof.
        """
        if self.motion_detected or self.blink_count >= self.blink_min_count:
            return True
        return False

    def reset(self):
        """
        Reset all state for next person/session.
        """
        self.motion_buffer.clear()
        self.blink_count = 0
        self.motion_detected = False
