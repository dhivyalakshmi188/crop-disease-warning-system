"""
alerts/alert_manager.py
Early Warning Mechanism (Paper Section III-D).

Handles:
  1) Alert Prioritization  (III-D-1) - High / Medium / Low / None
  2) Message Generation    (III-D-2) - structured, farmer-readable alert
  3) Delivery Channels     (III-D-3) - console (always), dashboard (via
     shared log file the Flask app reads), and an SMS stub you can wire
     to a real provider (e.g., Twilio) later.
"""

import csv
import os
from datetime import datetime

import config


def prioritize(r_total: float) -> str | None:
    """Section III-D-1: map a fused risk score to a priority level."""
    if r_total >= config.ALERT_THRESHOLDS["high"]:
        return "High Priority (Critical)"
    if r_total >= config.ALERT_THRESHOLDS["medium"]:
        return "Medium Priority (Warning)"
    if r_total >= config.ALERT_THRESHOLDS["low"]:
        return "Low Priority (Advisory)"
    return None  # below the low threshold -> no alert generated


def build_message(disease: str, fusion_result: dict, sensor_reading: dict, priority: str) -> dict:
    """Section III-D-2: Message Generation."""
    action = config.RECOMMENDED_ACTIONS.get(disease, "Consult an agricultural advisor.")
    disease_label = disease.replace("_", " ").title()

    context_parts = []
    if sensor_reading.get("humidity_pct", 0) >= 70:
        context_parts.append(f"high humidity ({sensor_reading['humidity_pct']}%)")
    if sensor_reading.get("leaf_wetness_hours", 0) >= 6:
        context_parts.append(f"prolonged leaf wetness ({sensor_reading['leaf_wetness_hours']} hours)")
    environmental_context = (
        " and ".join(context_parts).capitalize() + " favor disease spread."
        if context_parts else "Environmental conditions are within normal range."
    )

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "disease_name": f"{disease_label} Detected" if disease != "healthy" else "No Disease Detected",
        "risk_level": priority,
        "confidence": f"{fusion_result['p_disease'] * 100:.1f}%",
        "risk_score": fusion_result["r_total"],
        "affected_area": config.FIELD_ZONE_NAME,
        "recommended_action": action,
        "environmental_context": environmental_context,
    }


def _deliver_console(alert: dict):
    print("\n" + "=" * 60)
    print(f"  🚨 CROP DISEASE ALERT — {alert['risk_level']}")
    print("=" * 60)
    print(f"  Disease         : {alert['disease_name']}")
    print(f"  Confidence      : {alert['confidence']}")
    print(f"  Risk Score      : {alert['risk_score']}")
    print(f"  Affected Area   : {alert['affected_area']}")
    print(f"  Recommended     : {alert['recommended_action']}")
    print(f"  Context         : {alert['environmental_context']}")
    print(f"  Time            : {alert['timestamp']}")
    print("=" * 60 + "\n")


def _deliver_sms_stub(alert: dict):
    # Wire this up to a real SMS provider, e.g. Twilio:
    #   from twilio.rest import Client
    #   client = Client(account_sid, auth_token)
    #   client.messages.create(body=short_text, from_=FROM_NUMBER, to=farmer_number)
    short_text = (f"[ALERT] {alert['disease_name']} ({alert['risk_level']}) in "
                  f"{alert['affected_area']}. {alert['recommended_action']}")
    print(f"[SMS STUB] Would send: {short_text}")


def _log_to_dashboard_feed(alert: dict):
    """Append to a CSV that dashboard/app.py tails to show live alerts."""
    os.makedirs(os.path.dirname(config.ALERTS_LOG_PATH), exist_ok=True)
    file_exists = os.path.exists(config.ALERTS_LOG_PATH)
    with open(config.ALERTS_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(alert.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(alert)


def process_alert(disease: str, fusion_result: dict, sensor_reading: dict) -> dict | None:
    """
    Main entry point: given a detected disease + fusion result, decide
    whether to alert, build the message, and deliver it through all
    enabled channels. Returns the alert dict, or None if below threshold.
    """
    priority = prioritize(fusion_result["r_total"])
    if priority is None or disease == "healthy":
        return None

    alert = build_message(disease, fusion_result, sensor_reading, priority)

    if config.ENABLE_CONSOLE_ALERTS:
        _deliver_console(alert)
    if config.ENABLE_SMS_ALERTS:
        _deliver_sms_stub(alert)
    if config.ENABLE_DASHBOARD_ALERTS:
        _log_to_dashboard_feed(alert)

    return alert


if __name__ == "__main__":
    demo_fusion = {"p_disease": 0.87, "f_env": 0.72, "w_v": 0.6, "w_e": 0.4, "r_total": 0.81}
    demo_sensors = {"temperature_c": 22, "humidity_pct": 85, "leaf_wetness_hours": 12, "soil_moisture_pct": 60}
    process_alert("early_blight", demo_fusion, demo_sensors)
