"""Configuration for the TrainBisect backend."""

import os
import sys


API_VERSION = "0.1.0"
MAX_PAGE_SIZE = 5000
MAX_PAGE_OFFSET = sys.maxsize - MAX_PAGE_SIZE

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "TRAINBISECT_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
