"""
src/attendance.py

Handles attendance record creation, updates, and daily reports.
Now supports generating full daily attendance reports (Present + Absent).
"""

import os
import pandas as pd
from datetime import datetime, date
from src.db import load_encodings  # to fetch enrolled users

ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")
CSV_EXPORT_PATH = os.path.join(ATTENDANCE_DIR, "attendance.csv")


def ensure_attendance_file():
    """Ensure attendance Excel exists with proper headers."""
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
        df = pd.DataFrame(columns=["ID", "Name", "Timestamp", "Status"])
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[INFO] Created attendance file: {ATTENDANCE_FILE}")


def mark_attendance(user_id: str, name: str, timestamp: str, status: str = "Present"):
    """Append a new attendance entry for a user."""
    ensure_attendance_file()
    df = pd.read_excel(ATTENDANCE_FILE)
    new = pd.DataFrame([{"ID": user_id, "Name": name, "Timestamp": timestamp, "Status": status}])
    df = pd.concat([df, new], ignore_index=True)
    df.to_excel(ATTENDANCE_FILE, index=False)
    print(f"[ATTENDANCE] {status}: {user_id} | {name} | {timestamp}")
    return True


def update_attendance_status(user_id: str, name: str, prev_timestamp: str, new_status: str):
    """Update an existing attendance record’s status."""
    ensure_attendance_file()
    df = pd.read_excel(ATTENDANCE_FILE)
    mask = (df["ID"] == user_id) & (df["Name"] == name) & (df["Timestamp"] == prev_timestamp)
    if mask.any():
        df.loc[mask, "Status"] = new_status
        df.to_excel(ATTENDANCE_FILE, index=False)
        print(f"[UPDATE] {user_id} | {name} | {prev_timestamp} -> {new_status}")
    else:
        print(f"[WARN] No record found for {user_id} ({name}) at {prev_timestamp}")


def list_attendance(limit: int = 20):
    """Display the last few attendance records."""
    ensure_attendance_file()
    df = pd.read_excel(ATTENDANCE_FILE)
    if df.empty:
        print("[INFO] No attendance records found.")
        return
    print(df.tail(limit))


def generate_daily_report():
    """
    Generate a full report (Present + Absent) for all enrolled users.
    - Loads all users from encodings.pkl
    - Marks Present/Absent based on today's attendance
    - Saves Excel + CSV reports
    """
    ensure_attendance_file()
    db = load_encodings()
    if not db:
        print("[ERROR] No enrolled users found in database.")
        return

    today = date.today().strftime("%Y-%m-%d")
    df = pd.read_excel(ATTENDANCE_FILE)

    # Get today's attendance entries
    df_today = df[df["Timestamp"].str.startswith(today)] if not df.empty else pd.DataFrame()

    report_rows = []
    for uid, rec in db.items():
        name = rec["name"]
        match = df_today[df_today["ID"] == uid]
        if not match.empty:
            ts = match.iloc[-1]["Timestamp"]
            status = match.iloc[-1]["Status"]
        else:
            ts = f"{today} --"
            status = "Absent ❌"
        report_rows.append({"ID": uid, "Name": name, "Timestamp": ts, "Status": status})

    report_df = pd.DataFrame(report_rows)
    daily_path_xlsx = os.path.join(ATTENDANCE_DIR, f"report_{today}.xlsx")
    daily_path_csv = os.path.join(ATTENDANCE_DIR, f"report_{today}.csv")

    report_df.to_excel(daily_path_xlsx, index=False)
    report_df.to_csv(daily_path_csv, index=False)
    print(f"[REPORT] Daily report saved: {daily_path_xlsx}")
    print(f"[REPORT] CSV version saved: {daily_path_csv}")

    return report_df


def clear_attendance(confirm: bool = False):
    """Clear all attendance data safely."""
    if not confirm:
        print("[ABORT] Confirmation required: clear_attendance(confirm=True)")
        return False
    ensure_attendance_file()
    df = pd.DataFrame(columns=["ID", "Name", "Timestamp", "Status"])
    df.to_excel(ATTENDANCE_FILE, index=False)
    print("[INFO] Attendance cleared successfully.")
    return True


if __name__ == "__main__":
    ensure_attendance_file()
    generate_daily_report()
