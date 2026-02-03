"""
src/enroll.py

Handles the facial enrollment process for new users:
 - Captures multiple live samples (default: 10)
 - Validates that only one live face is visible
 - Saves the user's encodings in data/encodings.pkl
 - Updates enrollment metadata
"""

import os
import cv2
import time
from datetime import datetime
from src.face_utils import (
    ensure_dirs,
    get_face_encodings_from_image,
    register_new_user,
)
from src.db import load_encodings

SAMPLES = 10


def enroll_user():
    """Enroll a new user interactively."""
    ensure_dirs()
    print("\n====== Facial Enrollment ======")
    user_id = input("Enter User ID (e.g., B201464): ").strip()
    user_name = input("Enter Name (e.g., Siri): ").strip()

    if not user_id or not user_name:
        print("[ERROR] User ID and Name are required.")
        return

    print(f"\n✅ Starting enrollment for: {user_id} - {user_name}")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Unable to open camera.")
        return

    encodings = []
    captured = 0
    attempts = 0
    max_attempts = SAMPLES * 10

    print("\n[INFO] Please look into the camera and slowly turn your head "
          "left, right, up, and down as instructed.")

    while captured < SAMPLES and attempts < max_attempts:
        attempts += 1
        ret, frame = cam.read()
        if not ret:
            print("[WARN] Unable to read frame. Retrying...")
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encs, locs = get_face_encodings_from_image(frame)

        if len(locs) == 0:
            print("[INFO] No face detected. Ensure lighting is good.")
            continue
        elif len(locs) > 1:
            print("[WARN] Multiple faces detected! Only the enrollee should be visible.")
            continue

        enc = encs[0]
        encodings.append(enc)
        captured += 1

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_name = f"{user_id}_{captured}_{ts}.jpg"
        img_path = os.path.join("data/enrollments", img_name)
        cv2.imwrite(img_path, frame)

        print(f"[ENROLL] Captured {captured}/{SAMPLES} samples.")
        time.sleep(1.2)  # pause to let user adjust pose

    cam.release()
    cv2.destroyAllWindows()

    if captured < SAMPLES:
        print(f"[WARN] Only captured {captured}/{SAMPLES} frames. Enrollment incomplete.")
        return

    print(f"[INFO] Registering {user_id} -> {user_name} with {captured} embeddings...")
    register_new_user(user_id, user_name, encodings)

    print(f"\n✅ Enrollment completed successfully for {user_name} ({user_id}) at {datetime.now().strftime('%I:%M:%S %p')}")


if __name__ == "__main__":
    enroll_user()
