"""Centralized configuration for the PCB Workbench WebAPP.

All tuneable constants in one place. Environment variables override defaults
via os.environ.get() so Docker / systemd / .env files can set them without
touching code.
"""
from __future__ import annotations

import os

# --- Inference ---
WARMUP_BATCH_SIZE: int = int(os.environ.get("WEBAPP_WARMUP_BATCH_SIZE", "8"))
NMS_IOU: float = float(os.environ.get("WEBAPP_NMS_IOU", "0.7"))
CONF_THRESHOLD: float = float(os.environ.get("WEBAPP_CONF_THRESHOLD", "0.3"))

# --- Flask / HTTP ---
MAX_CONTENT_LENGTH: int = int(os.environ.get("WEBAPP_MAX_CONTENT_LENGTH", str(16 * 1024 * 1024)))  # 16 MB

# --- Rate limiting (per-IP, in-memory token bucket) ---
RATE_LIMIT_RPM: int = int(os.environ.get("WEBAPP_RATE_LIMIT_RPM", "5"))  # requests per minute

# --- CORS ---
# Comma-separated list of allowed origins. Empty string = same-origin only.
# Do NOT use "*" in production.
CORS_ALLOWED_ORIGINS: str = os.environ.get("WEBAPP_CORS_ORIGINS", "")
