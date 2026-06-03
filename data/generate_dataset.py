"""
Dataset Generator — Predictive Multi-Zone IoT BLDC Fan Control System
Simulates SHT31, PIR, and TSL2561 sensor readings across 3 zones over 24 hours.
Patent Reference: Indian Patent Application No. 202611002051
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

ZONES = ["bedroom", "living_room", "office"]

# Realistic base temperature profiles per zone (hourly mean)
BASE_TEMP = {
    "bedroom":     [27, 26.5, 26, 25.8, 25.5, 25.5, 26, 27, 28, 29, 30, 30.5,
                    31, 31.5, 31, 30.5, 30, 30, 30.5, 31, 31.5, 30, 29, 28],
    "living_room": [28, 27.5, 27, 26.8, 26.5, 27, 28, 29, 30, 31, 32, 33,
                    34, 34.5, 34, 33.5, 33, 33.5, 34, 34.5, 33, 31.5, 30, 29],
    "office":      [27, 26.5, 26, 25.8, 25.5, 26, 27, 28, 29.5, 30.5, 31.5, 32,
                    32.5, 32.5, 32, 31.5, 31, 30.5, 30, 29.5, 29, 28.5, 28, 27.5],
}

BASE_HUMIDITY = {
    "bedroom":     [62, 63, 64, 65, 66, 65, 63, 61, 59, 57, 55, 54,
                    53, 52, 52, 53, 54, 55, 56, 57, 58, 60, 61, 62],
    "living_room": [60, 61, 62, 63, 64, 63, 61, 59, 57, 55, 53, 51,
                    50, 49, 49, 50, 51, 52, 53, 55, 57, 58, 59, 60],
    "office":      [61, 62, 63, 64, 65, 64, 62, 60, 58, 56, 54, 52,
                    51, 50, 50, 51, 52, 53, 54, 55, 56, 58, 59, 60],
}

# Occupancy probability per zone per hour (0–1)
OCCUPANCY_PROB = {
    "bedroom":     [1,1,1,1,1,1,1,0.8,0.2,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.2,0.6,0.9,1],
    "living_room": [0.1,0.1,0.1,0.1,0.1,0.1,0.3,0.7,0.5,0.3,0.2,0.3,0.6,0.5,0.3,0.3,0.4,0.5,0.7,0.8,0.9,0.8,0.6,0.3],
    "office":      [0,0,0,0,0,0,0,0.1,0.8,0.95,0.95,0.95,0.7,0.95,0.95,0.95,0.9,0.8,0.3,0.1,0,0,0,0],
}

# Lux levels by hour (indoor ambient light)
LUX_PROFILE = [5, 3, 2, 2, 3, 10, 60, 150, 300, 400, 450, 500,
               480, 460, 420, 380, 300, 200, 100, 60, 40, 20, 10, 7]

# Electricity tariff ₹/kWh by hour
TARIFF = [3,3,3,3,3,3,5,5,6,6,6,6,
          6,6,6,6,6,8,8,8,8,8,5,4]


def generate_zone_data(zone_name, samples_per_hour=6, days=1):
    """Generate realistic minute-level sensor readings for one zone."""
    records = []
    base_time = datetime(2024, 6, 15, 0, 0, 0)

    total_minutes = days * 24 * 60
    interval_minutes = 60 // samples_per_hour

    for minute in range(0, total_minutes, interval_minutes):
        ts = base_time + timedelta(minutes=minute)
        hour = ts.hour
        frac = (minute % 60) / 60.0  # fractional hour

        # Interpolate base values smoothly between hours
        next_hour = (hour + 1) % 24
        t_base = (BASE_TEMP[zone_name][hour] * (1 - frac) +
                  BASE_TEMP[zone_name][next_hour] * frac)
        h_base = (BASE_HUMIDITY[zone_name][hour] * (1 - frac) +
                  BASE_HUMIDITY[zone_name][next_hour] * frac)

        # Add realistic sensor noise
        temperature = round(t_base + np.random.normal(0, 0.3), 2)
        humidity = round(np.clip(h_base + np.random.normal(0, 1.2), 30, 95), 2)

        # PIR occupancy with hysteresis
        occ_prob = OCCUPANCY_PROB[zone_name][hour]
        occupancy = int(np.random.random() < occ_prob)

        # Light with cloud flicker
        lux_base = LUX_PROFILE[hour]
        cloud_factor = np.random.uniform(0.7, 1.0) if 6 <= hour <= 18 else 1.0
        lux = round(max(0, lux_base * cloud_factor + np.random.normal(0, lux_base * 0.08)), 1)

        # Fan speed (what a naive fixed-speed controller would set)
        naive_fan_speed = _naive_fan_speed(temperature, occupancy)

        # Tariff
        tariff = TARIFF[hour]

        records.append({
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "zone": zone_name,
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "occupancy": occupancy,
            "lux": lux,
            "tariff_inr_kwh": tariff,
            "naive_fan_speed_pct": naive_fan_speed,
        })

    return pd.DataFrame(records)


def _naive_fan_speed(temp, occupancy):
    """Simple threshold-based fan speed (the 'dumb' controller baseline)."""
    if not occupancy:
        return 0
    if temp < 27:
        return 20
    elif temp < 29:
        return 40
    elif temp < 31:
        return 65
    elif temp < 33:
        return 80
    else:
        return 100


def generate_all_zones():
    frames = []
    for zone in ZONES:
        df = generate_zone_data(zone, samples_per_hour=6, days=1)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined.sort_values("timestamp", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


if __name__ == "__main__":
    os.makedirs(os.path.dirname(__file__) or ".", exist_ok=True)
    df = generate_all_zones()
    out_path = os.path.join(os.path.dirname(__file__), "sensor_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Dataset saved: {out_path}")
    print(f"Total records: {len(df)}")
    print(df.head(12).to_string())
