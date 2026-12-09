"""
fusion/fusion_engine.py
Multi-Modal Data Fusion Strategy (Paper Section III-C).

Implements the fusion formula exactly as described:

    R_total = w_v * P_disease + w_e * F_env

    F_env = (1/N) * sum(f_i(x_i))   for i = 1..N environmental features

Each f_i(x_i) is a normalized [0, 1] risk function for one environmental
feature. The paper's worked example is humidity:

    f_RH(RH) = 0                    if RH < 70%
             = (RH - 70) / 30       if 70% <= RH <= 100%

We define analogous risk functions for temperature and leaf wetness
using the "favorable condition" bands in config.py, so F_env combines
multiple environmental risk signals just like Section III-C-1 describes.
"""

import config


def _humidity_risk(humidity_pct: float) -> float:
    """f_RH(RH) exactly as given in the paper's worked example."""
    threshold = config.DISEASE_FAVORABLE_CONDITIONS["humidity_pct"]["threshold"]
    maximum = config.DISEASE_FAVORABLE_CONDITIONS["humidity_pct"]["max"]
    if humidity_pct < threshold:
        return 0.0
    return min(1.0, (humidity_pct - threshold) / (maximum - threshold))


def _temperature_risk(temperature_c: float) -> float:
    """Risk peaks inside the disease-favorable temperature band and falls
    off outside it (a triangular risk function, a common epidemiological
    modeling choice referenced in Section III-C-2)."""
    band = config.DISEASE_FAVORABLE_CONDITIONS["temperature_c"]
    low, high = band["low"], band["high"]
    mid = (low + high) / 2
    half_width = (high - low) / 2
    distance = abs(temperature_c - mid)
    if distance >= half_width * 2:
        return 0.0
    risk = 1.0 - (distance / (half_width * 2))
    return max(0.0, min(1.0, risk))


def _leaf_wetness_risk(leaf_wetness_hours: float) -> float:
    threshold = config.DISEASE_FAVORABLE_CONDITIONS["leaf_wetness_hours"]["threshold"]
    maximum = config.DISEASE_FAVORABLE_CONDITIONS["leaf_wetness_hours"]["max"]
    if leaf_wetness_hours < threshold:
        return 0.0
    return min(1.0, (leaf_wetness_hours - threshold) / (maximum - threshold))


def _soil_moisture_risk(soil_moisture_pct: float) -> float:
    threshold = config.DISEASE_FAVORABLE_CONDITIONS["soil_moisture_pct"]["threshold"]
    maximum = config.DISEASE_FAVORABLE_CONDITIONS["soil_moisture_pct"]["max"]
    if soil_moisture_pct < threshold:
        return 0.0
    return min(1.0, (soil_moisture_pct - threshold) / (maximum - threshold))


# Each entry maps a sensor reading key -> its risk function f_i(x_i)
RISK_FUNCTIONS = {
    "humidity_pct": _humidity_risk,
    "temperature_c": _temperature_risk,
    "leaf_wetness_hours": _leaf_wetness_risk,
    "soil_moisture_pct": _soil_moisture_risk,
}


def compute_environmental_risk(sensor_reading: dict) -> float:
    """F_env = (1/N) * sum(f_i(x_i)) -- Section III-C-2."""
    scores = [
        fn(sensor_reading[key])
        for key, fn in RISK_FUNCTIONS.items()
        if key in sensor_reading
    ]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_fused_risk(p_disease: float, sensor_reading: dict,
                        w_v: float = None, w_e: float = None) -> dict:
    """
    R_total = w_v * P_disease + w_e * F_env  -- Section III-C-2.

    Returns a dict with the components broken out so the dashboard/alert
    manager can explain *why* a score was produced (useful for farmer-facing
    "Environmental Context" messages, Section III-D-2).
    """
    w_v = config.VISUAL_WEIGHT if w_v is None else w_v
    w_e = config.ENV_WEIGHT if w_e is None else w_e

    f_env = compute_environmental_risk(sensor_reading)
    r_total = (w_v * p_disease) + (w_e * f_env)
    r_total = round(min(1.0, max(0.0, r_total)), 4)

    return {
        "p_disease": round(p_disease, 4),
        "f_env": round(f_env, 4),
        "w_v": w_v,
        "w_e": w_e,
        "r_total": r_total,
    }


if __name__ == "__main__":
    # Quick sanity check against the paper's own example numbers.
    demo_reading = {
        "temperature_c": 22.0,
        "humidity_pct": 85.0,
        "leaf_wetness_hours": 12.0,
        "soil_moisture_pct": 60.0,
    }
    print("F_env:", compute_environmental_risk(demo_reading))
    print(compute_fused_risk(p_disease=0.87, sensor_reading=demo_reading))
