
"""
database.py
SQLite storage for the Crop Disease Early Warning System.
"""

import os
import sqlite3
from datetime import datetime

import config


def get_connection():
    """Open a connection to the SQLite database."""
    os.makedirs(os.path.dirname(config.DATABASE_PATH), exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create the database tables if they do not already exist."""
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS system_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                temperature_c REAL,
                humidity_pct REAL,
                soil_moisture_pct REAL,
                leaf_wetness_hours REAL,
                predicted_disease TEXT,
                confidence REAL,
                latency_ms REAL,
                environmental_risk REAL,
                fused_risk REAL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                priority TEXT,
                disease TEXT,
                confidence REAL,
                risk_score REAL,
                field_zone TEXT,
                message TEXT
            )
        """)


def save_system_log(
    timestamp=None,
    temperature_c=None,
    humidity_pct=None,
    soil_moisture_pct=None,
    leaf_wetness_hours=None,
    predicted_disease=None,
    confidence=None,
    latency_ms=None,
    environmental_risk=None,
    fused_risk=None,
):
    """Save one complete monitoring cycle."""
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO system_logs (
                timestamp, temperature_c, humidity_pct,
                soil_moisture_pct, leaf_wetness_hours,
                predicted_disease, confidence, latency_ms,
                environmental_risk, fused_risk
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            temperature_c,
            humidity_pct,
            soil_moisture_pct,
            leaf_wetness_hours,
            predicted_disease,
            confidence,
            latency_ms,
            environmental_risk,
            fused_risk,
        ))


def save_alert(
    priority=None,
    disease=None,
    confidence=None,
    risk_score=None,
    field_zone=None,
    message=None,
    timestamp=None,
):
    """Save one generated alert."""
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO alerts (
                timestamp, priority, disease, confidence,
                risk_score, field_zone, message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            priority,
            disease,
            confidence,
            risk_score,
            field_zone,
            message,
        ))


def get_recent_logs(limit=20):
    """Return the most recent monitoring records."""
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM system_logs
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_recent_alerts(limit=20):
    """Return the most recent alerts."""
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT * FROM alerts
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    initialize_database()
    print("SQLite database initialized successfully.")
    print("Database:", config.DATABASE_PATH)
