"""Configuration for the TrainBisect backend."""

import os


API_VERSION = "0.1.0"

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "TRAINBISECT_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]