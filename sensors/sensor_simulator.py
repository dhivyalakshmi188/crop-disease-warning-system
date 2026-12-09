"""
sensor_simulator.py
Sensing Layer (Paper Section III-A-1).

Simulates the environmental sensor suite described in the paper:
  - DHT22 / SHT31   -> temperature, humidity
  - Capacitive probe -> soil moisture
  - Leaf wetness sensor -> cumulative leaf wetness duration

In a real deployment you would replace `read_environment()` with actual
GPIO / I2C reads (e.g., using the `adafruit-circuitpython-dht` library
on a Raspberry Pi). The rest of the pipeline (fusion, alerting) does not
care where the numbers come from, so swapping this module for real
hardware later requires no other code changes.
"""

import random
import time
from datetime import datetime

import config


class SensorSimulator:
    """Generates realistic, slowly-drifting environmental sensor readings."""

    def __init__(self, seed: int | None = None):
        if seed is not None:
            random.seed(seed)
        # Start near "normal" conditions and random-walk from there,
        # so consecutive readings look like a real field, not white noise.
        self.state = {
            "temperature_c": 24.0,
            "humidity_pct": 65.0,
            "soil_moisture_pct": 55.0,
            "leaf_wetness_hours": 2.0,
        }

    def _drift(self, key: str, step: float, low: float, high: float) -> float:
        value = self.state[key] + random.uniform(-step, step)
        value = max(low, min(high, value))
        self.state[key] = value
        return round(value, 2)

    def read_environment(self) -> dict:
        """Return one snapshot of all environmental sensor readings."""
        temperature = self._drift("temperature_c", 1.5, *config.SENSOR_RANGES["temperature_c"])
        humidity = self._drift("humidity_pct", 4.0, *config.SENSOR_RANGES["humidity_pct"])
        soil_moisture = self._drift("soil_moisture_pct", 3.0, *config.SENSOR_RANGES["soil_moisture_pct"])

        # Leaf wetness accumulates when humidity is high, dries otherwise
        # (mimics dew/rain behavior driving the leaf wetness sensor).
        if humidity > 80:
            self.state["leaf_wetness_hours"] = min(24, self.state["leaf_wetness_hours"] + 0.5)
        else:
            self.state["leaf_wetness_hours"] = max(0, self.state["leaf_wetness_hours"] - 0.3)
        leaf_wetness = round(self.state["leaf_wetness_hours"], 2)

        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "soil_moisture_pct": soil_moisture,
            "leaf_wetness_hours": leaf_wetness,
        }

    def force_disease_favorable_conditions(self):
        """Helper for demos: nudge readings into a high-risk band so you can
        see a HIGH priority alert fire without waiting for random drift."""
        self.state["humidity_pct"] = 88.0
        self.state["temperature_c"] = 22.0
        self.state["leaf_wetness_hours"] = 10.0


if __name__ == "__main__":
    # Quick manual test: print 5 sensor readings, one per second.
    sim = SensorSimulator(seed=42)
    for _ in range(5):
        print(sim.read_environment())
        time.sleep(1)
