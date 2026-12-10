
"""
alerts/alert_manager.py
Early Warning Mechanism (Paper Section III-D).

Handles:
  1) Alert Prioritization - High / Medium / Low / None
  2) Farmer-readable alert message generation
  3) Delivery channels:
       - Console
       - Dashboard CSV feed
       - Optional SMS stub
"""

import csv
import os
from datetime import datetime

import config


def is_healthy(disease: str) -> bool:
    """Check whether the predicted class represents a healthy crop."""
    return disease.strip().lower().endswith("healthy")


def format_disease_name(disease: str) -> str:
    """Convert model class names into readable disease names."""
    return " ".join(
        part for part in disease.split("_") if part
    ).title()


def prioritize(r_total: float) -> str | None:
    """Map a fused risk score to an alert priority."""

    if r_total >= config.ALERT_THRESHOLDS["high"]:
        return "High Priority (Critical)"

    if r_total >= config.ALERT_THRESHOLDS["medium"]:
        return "Medium Priority (Warning)"

    if r_total >= config.ALERT_THRESHOLDS["low"]:
        return "Low Priority (Advisory)"

    return None


def build_message(
    disease: str,
    fusion_result: dict,
    sensor_reading: dict,
    priority: str
) -> dict:
    """Generate a structured, farmer-readable alert."""

    action = config.RECOMMENDED_ACTIONS.get(
        disease,
        "Consult an agricultural advisor."
    )

    healthy = is_healthy(disease)

    disease_label = (
        "No Disease"
        if healthy
        else format_disease_name(disease)
    )

    context_parts = []

    humidity = sensor_reading.get("humidity_pct", 0)
    leaf_wetness = sensor_reading.get("leaf_wetness_hours", 0)

    if humidity >= 70:
        context_parts.append(f"high humidity ({humidity}%)")

    if leaf_wetness >= 6:
        context_parts.append(
            f"prolonged leaf wetness ({leaf_wetness} hours)"
        )

    if context_parts:
        environmental_context = (
            " and ".join(context_parts).capitalize()
            + " favor disease spread."
        )
    else:
        environmental_context = (
            "Environmental conditions are within normal range."
        )

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "disease_name": (
            "No Disease Detected"
            if healthy
            else f"{disease_label} Detected"
        ),
        "risk_level": priority,
        "confidence": f"{fusion_result['p_disease'] * 100:.1f}%",
        "risk_score": fusion_result["r_total"],
        "affected_area": config.FIELD_ZONE_NAME,
        "recommended_action": action,
        "environmental_context": environmental_context,
    }


def _deliver_console(alert: dict) -> None:
    """Display an alert in the terminal."""

    print("\n" + "=" * 60)
    print(f"  CROP DISEASE ALERT - {alert['risk_level']}")
    print("=" * 60)
    print(f"  Disease         : {alert['disease_name']}")
    print(f"  Confidence      : {alert['confidence']}")
    print(f"  Risk Score      : {alert['risk_score']:.4f}")
    print(f"  Affected Area   : {alert['affected_area']}")
    print(f"  Recommended     : {alert['recommended_action']}")
    print(f"  Context         : {alert['environmental_context']}")
    print(f"  Time            : {alert['timestamp']}")
    print("=" * 60 + "\n")


def _deliver_sms_stub(alert: dict) -> None:
    """Placeholder for future SMS-provider integration."""

    short_text = (
        f"[ALERT] {alert['disease_name']} "
        f"({alert['risk_level']}) in "
        f"{alert['affected_area']}. "
        f"{alert['recommended_action']}"
    )

    print(f"[SMS STUB] Would send: {short_text}")


def _log_to_dashboard_feed(alert: dict) -> None:
    """Append the alert to the CSV feed used by the Flask dashboard."""

    log_directory = os.path.dirname(config.ALERTS_LOG_PATH)

    if log_directory:
        os.makedirs(log_directory, exist_ok=True)

    file_exists = os.path.exists(config.ALERTS_LOG_PATH)

    with open(
        config.ALERTS_LOG_PATH,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(alert.keys())
        )

        if not file_exists or os.path.getsize(config.ALERTS_LOG_PATH) == 0:
            writer.writeheader()

        writer.writerow(alert)


def process_alert(
    disease: str,
    fusion_result: dict,
    sensor_reading: dict
) -> dict | None:
    """
    Main alert-processing entry point.

    Healthy predictions never generate disease alerts.
    """

    if is_healthy(disease):
        return None

    priority = prioritize(fusion_result["r_total"])

    if priority is None:
        return None

    alert = build_message(
        disease,
        fusion_result,
        sensor_reading,
        priority
    )

    if config.ENABLE_CONSOLE_ALERTS:
        _deliver_console(alert)

    if config.ENABLE_SMS_ALERTS:
        _deliver_sms_stub(alert)

    if config.ENABLE_DASHBOARD_ALERTS:
        _log_to_dashboard_feed(alert)

    return alert


if __name__ == "__main__":

    demo_fusion = {
        "p_disease": 0.87,
        "f_env": 0.72,
        "w_v": 0.6,
        "w_e": 0.4,
        "r_total": 0.81
    }

    demo_sensors = {
        "temperature_c": 22,
        "humidity_pct": 85,
        "leaf_wetness_hours": 12,
        "soil_moisture_pct": 60
    }

    process_alert(
        "Potato___Early_blight",
        demo_fusion,
        demo_sensors
    )
