"""
src/recognize.py — Robust facial recognition + liveness detection
Now includes:
 - Multi-frame confirmation before marking attendance
 - Stricter face distance threshold
 - Auto exit after verification
 - Strong anti-photo spoofing using motion+blink checks
"""

import os
import time
from datetime import datetime
from collections import defaultdict, deque
import cv2
import numpy as np
import pandas as pd
import face_recognition

from src.face_utils import (
    ensure_dirs,
    get_face_encodings_from_image,
    find_best_match,
    format_timestamp_12h,
)
from src.db import load_encodings


# ========================
# CONFIG
# ========================
ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

# Recognition settings
TOLERANCE = 0.55
MAX_RECOG_DISTANCE = 0.45          # stricter threshold
CONFIRM_FRAMES_REQUIRED = 8        # must be stable for N frames before marking
VERIFICATION_SECONDS = 20

# Motion analysis
MOTION_IMG_SIZE = 100
MOTION_HISTORY_SECONDS = 2.5
FRAME_RATE = 10
MOTION_BUFFER_SIZE = int(MOTION_HISTORY_SECONDS * FRAME_RATE)
MOTION_DIFF_THRESHOLD = 10.0       # ignore small flickers
BLINK_EAR_THRESHOLD = 0.20
BLINK_MIN_COUNT = 1

# Exit
NO_FACE_EXIT_SECONDS = 5.0


# ========================
# Attendance utilities
# ========================
def ensure_attendance_file():
    """Ensure attendance file exists with proper header."""
    if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
        df = pd.DataFrame(columns=["ID", "Name", "Timestamp", "Status"])
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[INFO] Created attendance file: {ATTENDANCE_FILE}")


def append_attendance_row(user_id: str, name: str, timestamp: str, status: str):
    ensure_attendance_file()
    df = pd.read_excel(ATTENDANCE_FILE)
    new = pd.DataFrame([{"ID": user_id, "Name": name, "Timestamp": timestamp, "Status": status}])
    df = pd.concat([df, new], ignore_index=True)
    df.to_excel(ATTENDANCE_FILE, index=False)
    print(f"[ATTENDANCE] {status}: {user_id} | {name} | {timestamp}")


def update_last_attendance_status(user_id: str, name: str, prev_timestamp: str, new_status: str):
    ensure_attendance_file()
    df = pd.read_excel(ATTENDANCE_FILE)
    mask = (df["ID"] == user_id) & (df["Name"] == name) & (df["Timestamp"] == prev_timestamp)
    if mask.any():
        df.loc[mask, "Status"] = new_status
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[UPDATE] {user_id} | {name} | {prev_timestamp} -> {new_status}")
    else:
        mask2 = (df["ID"] == user_id) & (df["Name"] == name)
        if mask2.any():
            idx = df[mask2].index[-1]
            old_ts = df.at[idx, "Timestamp"]
            df.at[idx, "Status"] = new_status
            df.to_excel(ATTENDANCE_FILE, index=False)
            print(f"[UPDATE] {user_id} | {name} | {old_ts} -> {new_status}")


# ========================
# Helpers
# ========================
def crop_bbox(frame, bbox):
    top, right, bottom, left = bbox
    h, w = frame.shape[:2]
    top, left = max(0, top), max(0, left)
    bottom, right = min(h, bottom), min(w, right)
    if bottom <= top or right <= left:
        return None
    return frame[top:bottom, left:right]


def mean_abs_diff(a, b):
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def resize_gray(img, size=MOTION_IMG_SIZE):
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.resize(gray, (size, size))
    return gray_r


def landmark_eye_ear(landmarks, left=True):
    try:
        eye_pts = landmarks["left_eye"] if left else landmarks["right_eye"]
        p2, p6 = np.array(eye_pts[1]), np.array(eye_pts[5])
        p3, p5 = np.array(eye_pts[2]), np.array(eye_pts[4])
        p1, p4 = np.array(eye_pts[0]), np.array(eye_pts[3])
        vert = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / 2.0
        horiz = np.linalg.norm(p1 - p4)
        if horiz == 0:
            return None
        return vert / horiz
    except Exception:
        return None


# ========================
# MAIN LOGIC
# ========================
def recognize_and_mark_once(camera_index: int = 0):
    ensure_dirs()
    ensure_attendance_file()

    db = load_encodings()
    if not db:
        print("[ERROR] No enrolled users found.")
        return

    session_marked = {}
    motion_buffers = defaultdict(lambda: deque(maxlen=MOTION_BUFFER_SIZE))
    pre_confirmed = defaultdict(lambda: {"count": 0, "last_seen": 0, "locked": False})
    last_activity_time = time.time()

    video = cv2.VideoCapture(camera_index)
    if not video.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    print("[RECOG] Starting camera. Press 'q' to quit.")

    try:
        while True:
            ret, frame = video.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings, locations = get_face_encodings_from_image(frame)

            now = time.time()
            seen_face = False

            for (encoding, loc) in zip(encodings, locations):
                seen_face = True
                user_id, name, dist = find_best_match(encoding, db, tolerance=TOLERANCE)

                top, right, bottom, left = loc

                # unknown or weak match
                if user_id is None or dist > MAX_RECOG_DISTANCE:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.putText(frame, "Unknown", (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    continue

                # multi-frame confirmation
                conf = pre_confirmed[user_id]
                if not conf["locked"]:
                    if now - conf["last_seen"] < 1.0:
                        conf["count"] += 1
                    else:
                        conf["count"] = 1
                    conf["last_seen"] = now

                    if conf["count"] >= CONFIRM_FRAMES_REQUIRED:
                        conf["locked"] = True
                        print(f"[VERIFY] {name} confirmed in {conf['count']} frames, dist={dist:.3f}")
                    else:
                        cv2.putText(frame,
                                    f"Verifying {name} ({conf['count']}/{CONFIRM_FRAMES_REQUIRED})",
                                    (left, top - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 255), 2)
                        continue

                # mark attendance only after confirmation
                if user_id not in session_marked:
                    ts = format_timestamp_12h()
                    append_attendance_row(user_id, name, ts, "Present")
                    session_marked[user_id] = {
                        "timestamp": ts,
                        "monitor_end": now + VERIFICATION_SECONDS,
                        "motion": False,
                        "blink": 0,
                        "verified": False,
                    }
                    print(f"[RECOG] {name} recognized at {ts}. Monitoring {VERIFICATION_SECONDS}s.")
                    continue

                info = session_marked[user_id]

                # motion/blink verification window
                if now < info["monitor_end"]:
                    crop = crop_bbox(frame, loc)
                    gray_r = resize_gray(crop)
                    if gray_r is not None:
                        motion_buffers[user_id].append(gray_r)
                        if len(motion_buffers[user_id]) >= 2:
                            diffs = [
                                mean_abs_diff(motion_buffers[user_id][i], motion_buffers[user_id][i + 1])
                                for i in range(len(motion_buffers[user_id]) - 1)
                            ]
                            avg_motion = np.mean(diffs)
                            if avg_motion >= MOTION_DIFF_THRESHOLD * 1.5:
                                info["motion"] = True
                                last_activity_time = now

                    # Blink check
                    try:
                        lms = face_recognition.face_landmarks(rgb, [loc])
                        if lms:
                            lm = lms[0]
                            left_ear = landmark_eye_ear(lm, left=True)
                            right_ear = landmark_eye_ear(lm, left=False)
                            if (left_ear and left_ear < BLINK_EAR_THRESHOLD) or \
                               (right_ear and right_ear < BLINK_EAR_THRESHOLD):
                                info["blink"] += 1
                                last_activity_time = now
                    except Exception:
                        pass

                elif not info["verified"]:
                    # --- Debug info ---
                    print(f"[DEBUG] {name}: motion={info['motion']}, blinks={info['blink']}")

                    # --- Stronger spoof rule: require BOTH motion AND blink ---
                    if not (info["motion"] and info["blink"] >= BLINK_MIN_COUNT + 1):
                        update_last_attendance_status(user_id, name, info["timestamp"],
                                                      "Spoof Detected – Attendance Revoked")
                        print(f"[SPOOF] {name} likely photo/video. Attendance revoked.")
                    else:
                        print(f"[LIVE] {name} verified live. Attendance confirmed.")
                    info["verified"] = True
                    last_activity_time = now

            cv2.imshow("Recognition - Press 'q' to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[EXIT] Manual quit.")
                break

            # Exit when done
            if session_marked:
                all_done = all(i["verified"] or now > i["monitor_end"] for i in session_marked.values())
                if all_done and (time.time() - last_activity_time) > NO_FACE_EXIT_SECONDS:
                    print("[EXIT] All verified. Auto exit.")
                    break

    finally:
        video.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released. Exiting.")


if __name__ == "__main__":
    ensure_dirs()
    recognize_and_mark_once()
