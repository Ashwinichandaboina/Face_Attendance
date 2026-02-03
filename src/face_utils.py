"""
src/face_utils.py

Handles all low-level face operations:
- Capturing enrollment images
- Extracting face encodings
- Saving/loading the known encodings DB
"""

import os
import cv2
import pickle
import time
from datetime import datetime
import numpy as np
import face_recognition

# Paths
ENCODINGS_PATH = os.path.join("data", "encodings.pkl")
RAW_IMAGES_DIR = os.path.join("data", "raw_images")
ENROLLMENTS_DIR = os.path.join("data", "enrollments")


def ensure_dirs():
    """Ensure required folders exist."""
    os.makedirs(RAW_IMAGES_DIR, exist_ok=True)
    os.makedirs(ENROLLMENTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(ENCODINGS_PATH), exist_ok=True)


def load_encodings(encodings_path: str = ENCODINGS_PATH):
    """Load known encodings (returns dict)."""
    if not os.path.exists(encodings_path):
        return {}
    with open(encodings_path, "rb") as f:
        data = pickle.load(f)
    for uid, rec in data.items():
        if "encodings" in rec:
            rec["encodings"] = [np.array(e) for e in rec["encodings"]]
    return data


def save_encodings(data: dict, encodings_path: str = ENCODINGS_PATH):
    """Save encodings DB safely."""
    tmp = encodings_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, encodings_path)
    print(f"[INFO] Encodings saved to {encodings_path}")


def format_timestamp_12h(dt=None):
    """Return 12-hour timestamp (e.g., 2025-10-17 07:32:10 PM)."""
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y-%m-%d %I:%M:%S %p")


def get_face_encodings_from_image(image_bgr):
    """Return (encodings, locations) for all faces in a frame."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb, model="hog")
    if not locs:
        return [], []
    encs = face_recognition.face_encodings(rgb, locs)
    return encs, locs


def extract_face_embeddings(image_bgr, face_location=None):
    """Wrapper: return single face embedding."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if face_location is not None:
        encs = face_recognition.face_encodings(rgb, [face_location])
    else:
        locs = face_recognition.face_locations(rgb, model="hog")
        encs = face_recognition.face_encodings(rgb, locs)
    if not encs:
        return None
    return encs[0]


def capture_frames_for_enrollment(user_id, user_name, samples=10, camera_index=0):
    """Capture multiple frames from webcam for user enrollment."""
    ensure_dirs()
    cam = cv2.VideoCapture(camera_index)
    if not cam.isOpened():
        raise RuntimeError("[ERROR] Camera not accessible!")

    print(f"\n[ENROLL] Starting for ID={user_id}, Name={user_name}")
    print("[ENROLL] Please face the camera. System will capture 10 different angles automatically.\n")

    encodings = []
    count = 0
    attempt = 0

    while count < samples and attempt < samples * 10:
        attempt += 1
        ret, frame = cam.read()
        if not ret:
            continue

        encs, locs = get_face_encodings_from_image(frame)
        if len(locs) != 1:
            continue  # ignore frames with no/multiple faces

        enc = encs[0]
        encodings.append(enc)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_name = f"{user_id}_{count+1}_{ts}.jpg"
        cv2.imwrite(os.path.join(ENROLLMENTS_DIR, img_name), frame)
        count += 1
        print(f"[ENROLL] Captured {count}/{samples}")

        time.sleep(1.2)

    cam.release()
    cv2.destroyAllWindows()
    if count < samples:
        print(f"[ENROLL] Captured only {count}/{samples}. Retry for better results.")
        return []
    print(f"[ENROLL] Enrollment complete for {user_name}.")
    return encodings


def register_new_user(user_id, user_name, encodings_list, encodings_path=ENCODINGS_PATH):
    """Add or update user in the encoding DB."""
    ensure_dirs()
    db = load_encodings(encodings_path)

    if user_id in db:
        print(f"[DB] Updating existing user {user_id} ({user_name})")
        db[user_id]["encodings"].extend(encodings_list)
        db[user_id]["samples"] = len(db[user_id]["encodings"])
        db[user_id]["last_updated"] = datetime.now().isoformat()
    else:
        db[user_id] = {
            "id": user_id,
            "name": user_name,
            "encodings": encodings_list,
            "samples": len(encodings_list),
            "last_updated": datetime.now().isoformat()
        }
        print(f"[DB] Added new user {user_name} ({user_id})")

    save_encodings(db, encodings_path)
    return db[user_id]


def find_best_match(unknown_encoding, db, tolerance=0.55):
    """Find closest known user for a given embedding."""
    best_id, best_name, best_dist = None, None, None
    for uid, rec in db.items():
        for enc in rec["encodings"]:
            dist = np.linalg.norm(enc - unknown_encoding)
            if best_dist is None or dist < best_dist:
                best_id, best_name, best_dist = uid, rec["name"], dist
    if best_dist is not None and best_dist <= tolerance:
        return best_id, best_name, best_dist
    return None, None, best_dist


if __name__ == "__main__":
    print("face_utils quick test:")
    ensure_dirs()
    db = load_encodings()
    print(f"Users in DB: {len(db)}")
    for uid, rec in db.items():
        print(f"  - {uid}: {rec['name']}, {rec['samples']} samples, last updated {rec['last_updated']}")
