"""
main.py
IoT-Based Intelligent Crop Disease Early Warning System Using Edge AI
----------------------------------------------------------------------

Full pipeline:

Sensing Layer
    ↓
Edge Intelligence Layer
    ↓
Multi-Modal Fusion
    ↓
Decision Logic
    ↓
Alerting
    ↓
Dashboard / Logging
"""

import csv
import os
import time

import config
from sensors.sensor_simulator import SensorSimulator
from edge_ai.infer import DiseaseDetector
from fusion.fusion_engine import compute_fused_risk
from alerts.alert_manager import process_alert


def log_cycle(
    sensor_reading: dict,
    prediction: dict,
    fusion_result: dict
):
    """Save each complete cycle to the CSV log."""

    os.makedirs(
        os.path.dirname(config.LOG_PATH),
        exist_ok=True
    )

    file_exists = os.path.exists(config.LOG_PATH)

    row = {
        "timestamp": sensor_reading["timestamp"],
        "temperature_c": sensor_reading["temperature_c"],
        "humidity_pct": sensor_reading["humidity_pct"],
        "soil_moisture_pct": sensor_reading["soil_moisture_pct"],
        "leaf_wetness_hours": sensor_reading["leaf_wetness_hours"],
        "predicted_disease": prediction["disease"],
        "confidence": prediction["confidence"],
        "latency_ms": prediction["latency_ms"],
        "f_env": fusion_result["f_env"],
        "r_total": fusion_result["r_total"],
    }

    with open(config.LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    return row


def run_cycle(
    sensor_sim: SensorSimulator,
    detector: DiseaseDetector,
    image_path: str = None
):
    """Run one complete sense → infer → fuse → alert cycle."""

    # --------------------------------------------------
    # 1. SENSING LAYER
    # --------------------------------------------------
    sensor_reading = sensor_sim.read_environment()

    # --------------------------------------------------
    # 2. EDGE AI INTELLIGENCE LAYER
    # --------------------------------------------------
    prediction = detector.predict(image_path)

    # --------------------------------------------------
    # 3. MULTI-MODAL FUSION
    # --------------------------------------------------
    fusion_result = compute_fused_risk(
        p_disease=(
            prediction["confidence"]
            if prediction["disease"] != "healthy"
            else 0.0
        ),
        sensor_reading=sensor_reading,
    )

    # --------------------------------------------------
    # 4. DECISION + ALERTING
    # --------------------------------------------------
    alert = process_alert(
        prediction["disease"],
        fusion_result,
        sensor_reading
    )

    # --------------------------------------------------
    # 5. LOGGING
    # --------------------------------------------------
    row = log_cycle(
        sensor_reading,
        prediction,
        fusion_result
    )

    # If there is no alert, show the normal prediction
    if alert is None:
        print(
            f"[{sensor_reading['timestamp']}] "
            f"Prediction: {prediction['disease']} "
            f"({prediction['confidence'] * 100:.1f}%) | "
            f"R_total={fusion_result['r_total']} | "
            f"latency={prediction['latency_ms']}ms | "
            f"No alert (below threshold)"
        )

    return row, alert


def main():

    print("=" * 60)
    print(" IoT-Based Intelligent Crop Disease Early Warning System")

    print(
        " Mode:",
        "DEMO (simulated sensors + mock inference)"
        if config.DEMO_MODE
        else "LIVE (real model + real sensors)"
    )

    print("=" * 60)

    # --------------------------------------------------
    # CREATE SENSOR + AI OBJECTS
    # --------------------------------------------------
    sensor_sim = SensorSimulator()
    detector = DiseaseDetector()

    # --------------------------------------------------
    # REAL TEST IMAGE
    # --------------------------------------------------
    image_path = os.path.join(
        config.BASE_DIR,
        "test_images",
        "test.jpg"
    )

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Test image not found: {image_path}"
        )

    print(f"AI input image: {image_path}")
    print()

    # --------------------------------------------------
    # CONTINUOUS PIPELINE
    # --------------------------------------------------
    cycle = 0

    try:

        while True:

            cycle += 1

            run_cycle(
                sensor_sim,
                detector,
                image_path
            )

            time.sleep(
                config.CYCLE_INTERVAL_SECONDS
            )

    except KeyboardInterrupt:

        print(
            f"\nStopped after {cycle} cycles. Logs saved to:"
        )

        print(f"  - {config.LOG_PATH}")
        print(f"  - {config.ALERTS_LOG_PATH}")


if __name__ == "__main__":
    main()