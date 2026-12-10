
"""
main.py
IoT-Based Intelligent Crop Disease Early Warning System Using Edge AI
"""

import csv
import os
import time

import config
import database

from sensors.sensor_simulator import SensorSimulator
from edge_ai.infer import DiseaseDetector
from fusion.fusion_engine import compute_fused_risk
from alerts.alert_manager import process_alert


def log_cycle(sensor_reading, prediction, fusion_result):
    """Save each monitoring cycle to CSV and SQLite."""

    os.makedirs(os.path.dirname(config.LOG_PATH), exist_ok=True)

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

    file_exists = os.path.exists(config.LOG_PATH)

    with open(config.LOG_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if not file_exists or os.path.getsize(config.LOG_PATH) == 0:
            writer.writeheader()

        writer.writerow(row)

    # Save the same monitoring cycle to SQLite.
    database.save_system_log(
        timestamp=row["timestamp"],
        temperature_c=row["temperature_c"],
        humidity_pct=row["humidity_pct"],
        soil_moisture_pct=row["soil_moisture_pct"],
        leaf_wetness_hours=row["leaf_wetness_hours"],
        predicted_disease=row["predicted_disease"],
        confidence=row["confidence"],
        latency_ms=row["latency_ms"],
        environmental_risk=row["f_env"],
        fused_risk=row["r_total"],
    )

    return row


def log_alert_to_database(alert):
    """Save a generated alert to SQLite."""

    if alert is None:
        return

    database.save_alert(
        timestamp=alert["timestamp"],
        priority=alert["risk_level"],
        disease=alert["disease_name"],
        confidence=float(alert["confidence"].replace("%", "")) / 100,
        risk_score=alert["risk_score"],
        field_zone=alert["affected_area"],
        message=(
            f"{alert['recommended_action']} "
            f"{alert['environmental_context']}"
        ),
    )


def run_cycle(sensor_sim, detector, image_path=None):
    """Run one complete sensing, inference, fusion and alert cycle."""

    # 1. Sensing
    sensor_reading = sensor_sim.read_environment()

    # 2. Edge AI inference
    prediction = detector.predict(image_path)

    # 3. Multi-modal risk fusion
    disease = prediction["disease"]

    fusion_result = compute_fused_risk(
        p_disease=(
            prediction["confidence"]
            if not disease.lower().endswith("healthy")
            else 0.0
        ),
        sensor_reading=sensor_reading,
    )

    # 4. Alert processing
    alert = process_alert(
        disease,
        fusion_result,
        sensor_reading,
    )

    # 5. CSV and SQLite logging
    row = log_cycle(
        sensor_reading,
        prediction,
        fusion_result,
    )

    log_alert_to_database(alert)

    if alert is None:
        print(
            f"[{sensor_reading['timestamp']}] "
            f"Prediction: {disease} "
            f"({prediction['confidence'] * 100:.1f}%) | "
            f"R_total={fusion_result['r_total']:.4f} | "
            f"latency={prediction['latency_ms']}ms | "
            "No alert (below threshold)"
        )

    return row, alert


def main():

    # Initialize database tables.
    database.initialize_database()

    print("=" * 60)
    print(" IoT-Based Intelligent Crop Disease Early Warning System")

    print(
        " Mode:",
        "DEMO (simulated sensors + mock inference)"
        if config.DEMO_MODE
        else "LIVE (trained model + simulated sensors)"
    )

    print("=" * 60)

    sensor_sim = SensorSimulator()
    detector = DiseaseDetector()

    image_path = config.TEST_IMAGE_PATH

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Test image not found: {image_path}"
        )

    print(f"AI input image: {image_path}")
    print(f"SQLite database: {config.DATABASE_PATH}")
    print()

    cycle = 0

    try:
        while True:
            cycle += 1

            run_cycle(
                sensor_sim,
                detector,
                image_path,
            )

            time.sleep(config.CYCLE_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print(f"\nStopped after {cycle} cycles.")
        print("Logs saved to:")
        print(f"  - {config.LOG_PATH}")
        print(f"  - {config.ALERTS_LOG_PATH}")
        print(f"  - {config.DATABASE_PATH}")


if __name__ == "__main__":
    main()
