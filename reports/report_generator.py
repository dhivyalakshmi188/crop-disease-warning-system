
"""
reports/report_generator.py

PDF report generator for the IoT-Based Intelligent
Crop Disease Early Warning System Using Edge AI.
"""

import os
import sys
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

# Add project root to Python path.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import config
import database


REPORT_DIR = os.path.join(BASE_DIR, "reports")
REPORT_PATH = os.path.join(
    REPORT_DIR,
    "crop_disease_system_report.pdf"
)


def format_disease_name(name):
    """Convert model class names into readable names."""
    return " ".join(
        part for part in name.split("_") if part
    ).title()


def safe_value(value, suffix=""):
    """Format missing values safely."""
    if value is None:
        return "N/A"
    return f"{value}{suffix}"


def generate_pdf_report():
    """Generate a PDF report from SQLite records."""

    database.initialize_database()
    os.makedirs(REPORT_DIR, exist_ok=True)

    logs = database.get_recent_logs(50)
    alerts = database.get_recent_alerts(20)

    if not logs:
        raise ValueError(
            "No monitoring records found. Run the main application first."
        )

    latest = logs[0]

    document = SimpleDocTemplate(
        REPORT_PATH,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=22,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=16,
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7,
    )

    body_style = styles["BodyText"]

    story = []

    # --------------------------------------------------
    # TITLE
    # --------------------------------------------------
    story.append(
        Paragraph(
            "CROP DISEASE EARLY WARNING SYSTEM",
            title_style
        )
    )

    story.append(
        Paragraph(
            "IoT-Based Intelligent Crop Disease Early Warning "
            "System Using Edge AI",
            subtitle_style
        )
    )

    story.append(
        Paragraph(
            f"Report generated: "
            f"{datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            subtitle_style
        )
    )

    # --------------------------------------------------
    # LATEST MONITORING SUMMARY
    # --------------------------------------------------
    story.append(
        Paragraph("1. Latest Monitoring Summary", section_style)
    )

    disease = format_disease_name(
        latest["predicted_disease"] or "Unknown"
    )

    summary_data = [
        ["Parameter", "Recorded Value"],
        ["Timestamp", safe_value(latest["timestamp"])],
        ["Predicted Disease", disease],
        [
            "Model Confidence",
            safe_value(
                round(latest["confidence"] * 100, 2)
                if latest["confidence"] is not None else None,
                "%"
            )
        ],
        [
            "Inference Latency",
            safe_value(latest["latency_ms"], " ms")
        ],
        [
            "Environmental Risk",
            safe_value(latest["environmental_risk"])
        ],
        [
            "Fused Risk Score",
            safe_value(latest["fused_risk"])
        ],
        ["Field Zone", config.FIELD_ZONE_NAME],
    ]

    summary_table = Table(
        summary_data,
        colWidths=[65 * mm, 95 * mm],
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.append(summary_table)

    # --------------------------------------------------
    # SENSOR READINGS
    # --------------------------------------------------
    story.append(
        Paragraph("2. Environmental Sensor Readings", section_style)
    )

    sensor_data = [
        ["Sensor Parameter", "Reading"],
        [
            "Temperature",
            safe_value(latest["temperature_c"], " °C")
        ],
        [
            "Humidity",
            safe_value(latest["humidity_pct"], " %")
        ],
        [
            "Soil Moisture",
            safe_value(latest["soil_moisture_pct"], " %")
        ],
        [
            "Leaf Wetness",
            safe_value(latest["leaf_wetness_hours"], " hours")
        ],
    ]

    sensor_table = Table(
        sensor_data,
        colWidths=[65 * mm, 95 * mm],
    )

    sensor_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2874A6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))

    story.append(sensor_table)

    # --------------------------------------------------
    # MONITORING HISTORY
    # --------------------------------------------------
    story.append(
        Paragraph("3. Recent Monitoring History", section_style)
    )

    history_data = [[
        "Timestamp",
        "Prediction",
        "Confidence",
        "Risk"
    ]]

    for record in logs[:15]:
        confidence = record["confidence"]
        confidence_text = (
            f"{confidence * 100:.1f}%"
            if confidence is not None else "N/A"
        )

        history_data.append([
            str(record["timestamp"])[11:19],
            format_disease_name(
                record["predicted_disease"] or "Unknown"
            ),
            confidence_text,
            safe_value(record["fused_risk"]),
        ])

    history_table = Table(
        history_data,
        colWidths=[27 * mm, 72 * mm, 30 * mm, 25 * mm],
        repeatRows=1,
    )

    history_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))

    story.append(history_table)

    # --------------------------------------------------
    # ALERT HISTORY
    # --------------------------------------------------
    story.append(
        Paragraph("4. Recent Alert History", section_style)
    )

    if alerts:
        alert_data = [[
            "Timestamp",
            "Priority",
            "Disease",
            "Risk"
        ]]

        for alert in alerts[:10]:
            alert_data.append([
                str(alert["timestamp"])[11:19],
                alert["priority"] or "N/A",
                alert["disease"] or "N/A",
                safe_value(alert["risk_score"]),
            ])

        alert_table = Table(
            alert_data,
            colWidths=[27 * mm, 42 * mm, 65 * mm, 20 * mm],
            repeatRows=1,
        )

        alert_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#922B21")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))

        story.append(alert_table)

        story.append(Spacer(1, 8))

        for index, alert in enumerate(alerts[:5], start=1):
            story.append(
                Paragraph(
                    f"<b>Alert {index}:</b> "
                    f"{alert['disease']} — "
                    f"{alert['priority']}",
                    body_style
                )
            )

            story.append(
                Paragraph(
                    f"<b>Recommended action:</b> "
                    f"{alert['message'] or 'Consult an agricultural advisor.'}",
                    body_style
                )
            )

            story.append(Spacer(1, 5))

    else:
        story.append(
            Paragraph("No alerts have been recorded.", body_style)
        )

    # --------------------------------------------------
    # SYSTEM DESCRIPTION
    # --------------------------------------------------
    story.append(
        Paragraph("5. System Description", section_style)
    )

    story.append(
        Paragraph(
            "This software-simulated framework combines "
            "image-based crop disease classification using "
            "a MobileNetV3-Small TensorFlow Lite model, "
            "simulated environmental sensor readings, "
            "multi-modal risk fusion, and an early-warning "
            "alert mechanism. Monitoring records and alerts "
            "are stored in a local SQLite database.",
            body_style
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<b>Note:</b> Sensor readings in this implementation "
            "are simulated. Risk scores are illustrative and "
            "should not be treated as validated agricultural "
            "diagnoses or field-level predictions.",
            body_style
        )
    )

    # Build PDF.
    document.build(story)

    print("PDF report generated successfully!")
    print("Report location:", REPORT_PATH)

    return REPORT_PATH


if __name__ == "__main__":
    generate_pdf_report()
