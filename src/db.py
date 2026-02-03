"""
src/db.py

Handles loading and saving the face encodings database.
Keeps code modular and reusable for enrollment and recognition modules.
"""

import os
import pickle
import numpy as np
from datetime import datetime

# Path for encodings database
ENCODINGS_PATH = os.path.join("data", "encodings.pkl")


def ensure_dir_exists(path):
    """Ensure the parent directory for a given file path exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def load_encodings(encodings_path: str = ENCODINGS_PATH):
    """
    Load face encodings database.
    Returns a dict like:
      { user_id: {"id": id, "name": name, "encodings": [np.array], "samples": int, "last_updated": iso_str} }
    """
    if not os.path.exists(encodings_path) or os.path.getsize(encodings_path) == 0:
        return {}

    try:
        with open(encodings_path, "rb") as f:
            data = pickle.load(f)
        # ensure numpy array consistency
        for uid, rec in data.items():
            if "encodings" in rec:
                rec["encodings"] = [np.array(e) for e in rec["encodings"]]
        return data
    except Exception as e:
        print(f"[ERROR] Failed to load encodings: {e}")
        return {}


def save_encodings(data: dict, encodings_path: str = ENCODINGS_PATH):
    """Save encodings to disk safely."""
    ensure_dir_exists(encodings_path)
    tmp_path = encodings_path + ".tmp"

    with open(tmp_path, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp_path, encodings_path)
    print(f"[DB] Saved encodings database to {encodings_path}")


def add_or_update_user(user_id: str, user_name: str, encodings_list, encodings_path: str = ENCODINGS_PATH):
    """
    Add or update a user's face encodings in the database.
    """
    db = load_encodings(encodings_path)
    now = datetime.now().isoformat()

    if user_id in db:
        print(f"[DB] Updating user '{user_id}' ({user_name})")
        db[user_id]["encodings"].extend([np.array(e) for e in encodings_list])
        db[user_id]["samples"] = len(db[user_id]["encodings"])
        db[user_id]["last_updated"] = now
    else:
        print(f"[DB] Adding new user '{user_id}' ({user_name})")
        db[user_id] = {
            "id": user_id,
            "name": user_name,
            "encodings": [np.array(e) for e in encodings_list],
            "samples": len(encodings_list),
            "last_updated": now
        }

    save_encodings(db, encodings_path)
    return db[user_id]


if __name__ == "__main__":
    # quick standalone test
    print("[TEST] db.py quick check")
    test_db = load_encodings()
    print(f"Current users in DB: {list(test_db.keys()) or 'None'}")
    print("[INFO] db.py ready ✅")
