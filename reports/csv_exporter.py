
"""
reports/csv_exporter.py

Exports monitoring records and alerts from SQLite to CSV.
"""

import os
import sys
import csv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import database


REPORT_DIR = os.path.join(BASE_DIR, "reports")


def export_system_logs():
    """Export monitoring records to CSV."""

    os.makedirs(REPORT_DIR, exist_ok=True)

    records = database.get_recent_logs(10000)

    output_path = os.path.join(
        REPORT_DIR,
        "system_monitoring_report.csv"
    )

    fieldnames = [
        "id",
        "timestamp",
        "temperature_c",
        "humidity_pct",
        "soil_moisture_pct",
        "leaf_wetness_hours",
        "predicted_disease",
        "confidence",
        "latency_ms",
        "environmental_risk",
        "fused_risk",
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for record in records:
            writer.writerow({
                field: record[field]
                for field in fieldnames
            })

    print("Monitoring CSV exported:", output_path)
    print("Monitoring records:", len(records))

    return output_path


def export_alerts():
    """Export alert history to CSV."""

    os.makedirs(REPORT_DIR, exist_ok=True)

    records = database.get_recent_alerts(10000)

    output_path = os.path.join(
        REPORT_DIR,
        "alert_history_report.csv"
    )

    fieldnames = [
        "id",
        "timestamp",
        "priority",
        "disease",
        "confidence",
        "risk_score",
        "field_zone",
        "message",
    ]

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for record in records:
            writer.writerow({
                field: record[field]
                for field in fieldnames
            })

    print("Alert CSV exported:", output_path)
    print("Alert records:", len(records))

    return output_path


def generate_csv_reports():
    """Generate both CSV reports."""

    database.initialize_database()

    print("\nGenerating CSV reports...\n")

    export_system_logs()
    export_alerts()

    print("\nCSV report generation completed successfully!")


if __name__ == "__main__":
    generate_csv_reports()
