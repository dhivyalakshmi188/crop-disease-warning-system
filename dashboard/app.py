"""
dashboard/app.py
Application Layer - Web Dashboard (Paper Section III-A-4).

A lightweight Flask dashboard showing:
  - Latest sensor readings
  - Latest disease prediction + fused risk score
  - Live alert feed

Run with:
    python dashboard/app.py
Then open http://127.0.0.1:5000 in your browser.

Run this in one terminal, and `python main.py` in another so there's
data flowing in for the dashboard to display.
"""

import csv
import os
import sys

from flask import Flask, jsonify, render_template

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

app = Flask(__name__)


def read_last_rows(path: str, n: int = 20):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-n:]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/latest")
def api_latest():
    history = read_last_rows(config.LOG_PATH, n=50)
    alerts = read_last_rows(config.ALERTS_LOG_PATH, n=20)
    latest = history[-1] if history else None
    return jsonify({
        "latest": latest,
        "history": history,
        "alerts": list(reversed(alerts)),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
