"""
logger.py

Centralized logging setup for the facial attendance system.
Logs are saved to both console and rotating daily log files.
"""

import os
import logging
from datetime import datetime

# Directory to store logs
LOG_DIR = os.path.join("logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Log file name based on date
log_filename = os.path.join(LOG_DIR, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.log")

# Configure root logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(log_filename, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# Get module-specific logger
def get_logger(name="facial_attendance"):
    """Return a configured logger for use in any module."""
    return logging.getLogger(name)


if __name__ == "__main__":
    # Quick self-test
    log = get_logger("test_logger")
    log.info("Logger initialized successfully.")
    log.warning("This is a warning message.")
    log.error("This is an error message.")
