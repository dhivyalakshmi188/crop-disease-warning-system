"""
config.py
Central configuration for the IoT-Based Intelligent Crop Disease
Early Warning System Using Edge AI.

All tunable parameters from the paper live here so you can adjust
thresholds/weights without touching logic code.
"""

import os

# ---------------------------------------------------------------------
# GENERAL
# ---------------------------------------------------------------------
# DEMO_MODE = True  -> no camera / no trained model needed. Sensor readings
#                       are simulated and disease predictions are drawn from
#                       a realistic mock distribution. Good for first run.
# DEMO_MODE = False -> uses a real trained model (models/crop_disease_model.tflite)
#                       and reads real images from CAMERA_SOURCE.
DEMO_MODE = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "crop_disease_model.tflite")
TEST_IMAGE_PATH = os.path.join(BASE_DIR, "test_images", "test.jpg")
LOG_PATH = os.path.join(BASE_DIR, "logs", "system_log.csv")
ALERTS_LOG_PATH = os.path.join(BASE_DIR, "logs", "alerts_log.csv")
DATABASE_PATH = os.path.join(BASE_DIR, "logs", "crop_disease.db")

# Camera source: 0 = default webcam, or a folder of images for DEMO_MODE
CAMERA_SOURCE = 0
SAMPLE_IMAGE_DIR = os.path.join(BASE_DIR, "data", "sample_images")

# How often the main loop runs one full sense->infer->fuse->alert cycle (seconds)
CYCLE_INTERVAL_SECONDS = 5  # paper uses hours in real deployment; short for demo

# ---------------------------------------------------------------------
# DISEASE CLASSES (Section III-B-1: Base Architecture)
# Matches common foliar diseases mentioned in the paper for
# rice / wheat / maize / tomato.
# ---------------------------------------------------------------------
DISEASE_CLASSES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
]

# Image size expected by the edge model (Section III-B-1)
IMAGE_SIZE = (224, 224)

# ---------------------------------------------------------------------
# ENVIRONMENTAL SENSOR RANGES (Section III-A-1: Sensing Layer)
# Used both for the simulator and for validating real sensor readings.
# ---------------------------------------------------------------------
SENSOR_RANGES = {
    "temperature_c": (-40, 80),      # DHT22 / SHT31
    "humidity_pct": (0, 100),        # DHT22 / SHT31
    "soil_moisture_pct": (0, 100),   # capacitive soil moisture sensor
    "leaf_wetness_hours": (0, 24),   # cumulative hours in the observation window
}

# Disease-favorable environmental ranges used by the risk functions
# in Section III-C-2 (Fusion Algorithm). These are illustrative,
# loosely modeled on late-blight-style epidemiology as in the paper's example.
DISEASE_FAVORABLE_CONDITIONS = {
    "humidity_pct": {"threshold": 70, "max": 100},   # f(RH) example from paper
    "temperature_c": {"low": 15, "high": 25},         # favorable band
    "leaf_wetness_hours": {"threshold": 6, "max": 12},
    "soil_moisture_pct": {"threshold": 60, "max": 100},
}

# ---------------------------------------------------------------------
# MULTI-MODAL FUSION (Section III-C-2)
# R_total = w_v * P_disease + w_e * F_env
# ---------------------------------------------------------------------
VISUAL_WEIGHT = 0.6   # w_v
ENV_WEIGHT = 0.4       # w_e

# ---------------------------------------------------------------------
# ALERT THRESHOLDS (Section III-D-1: Alert Prioritization)
# ---------------------------------------------------------------------
ALERT_THRESHOLDS = {
    "high": 0.8,     # R_total >= 0.8  -> Critical
    "medium": 0.5,   # 0.5 <= R_total < 0.8 -> Warning
    "low": 0.3,      # 0.3 <= R_total < 0.5 -> Advisory
    # below 0.3 -> no alert
}

RECOMMENDED_ACTIONS = {
    "Pepper__bell___Bacterial_spot":
        "Remove affected leaves, avoid overhead irrigation, and consult an agricultural advisor.",

    "Pepper__bell___healthy":
        "No action required. Continue routine crop monitoring.",

    "Potato___Early_blight":
        "Remove affected leaves, improve field sanitation, and consult an agricultural advisor about suitable fungicide treatment.",

    "Potato___Late_blight":
        "Isolate affected plants, remove infected material safely, and seek prompt agricultural advice.",
}


# ---------------------------------------------------------------------
# DELIVERY CHANNELS (Section III-D-3)
# These are stubs you can wire to real services later (Twilio for SMS, etc.)
# ---------------------------------------------------------------------
ENABLE_CONSOLE_ALERTS = True
ENABLE_SMS_ALERTS = False     # requires a real SMS provider (e.g., Twilio) - stubbed
ENABLE_DASHBOARD_ALERTS = True

FIELD_ZONE_NAME = "Field Zone A3"
