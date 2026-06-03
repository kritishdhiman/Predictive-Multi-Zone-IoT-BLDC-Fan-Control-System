"""
Multi-Zone BLDC Fan Controller
Handles: predictive fan speed, behavioral learning, pressure differential logic,
and dynamic energy arbitrage (pre-cooling, battery simulation).
Patent Reference: Indian Patent Application No. 202611002051
"""

import numpy as np
import pandas as pd

ZONES = ["bedroom", "living_room", "office"]

# Comfort temperature targets per activity (°C)
COMFORT_TARGETS = {
    "sleeping":    {"target": 26.0, "tolerance": 0.5},
    "working":     {"target": 27.5, "tolerance": 0.8},
    "exercising":  {"target": 25.5, "tolerance": 0.5},
    "idle":        {"target": 28.0, "tolerance": 1.0},
}

# User schedule: (hour_start, hour_end, activity)
USER_SCHEDULE = [
    (23, 24, "sleeping"),
    (0,   7, "sleeping"),
    (7,   9, "idle"),
    (9,  17, "working"),
    (17, 18, "idle"),
    (18, 19, "exercising"),
    (19, 23, "idle"),
]

# Electricity tariff ₹/kWh by hour
TARIFF = [3,3,3,3,3,3,5,5,6,6,6,6,
          6,6,6,6,6,8,8,8,8,8,5,4]

# Fan power model: speed% → Watts (BLDC, non-linear)
def fan_watts(speed_pct):
    # BLDC fans follow roughly cubic power law
    return max(0.0, 5.0 + 45.0 * (speed_pct / 100) ** 2.5)


def get_activity(hour):
    for start, end, activity in USER_SCHEDULE:
        if start <= hour < end:
            return activity
    return "idle"


def compute_smart_fan_speed(current_temp, predicted_30min, zone, hour, tariff_now,
                             occupancy, zone_temps=None):
    """
    Compute optimal fan speed using:
    - Predictive thermal load (30-min ahead)
    - Behavioral comfort target
    - Tariff-aware pre-cooling
    - Pressure differential balancing
    - Occupancy gating
    Returns: fan_speed_pct (0–100), reason string
    """
    if not occupancy:
        return 0, "unoccupied"

    activity = get_activity(hour)
    profile = COMFORT_TARGETS[activity]
    target = profile["target"]
    tolerance = profile["tolerance"]

    # Base error from predicted temperature (proactive)
    temp_error = predicted_30min - target

    # Proportional speed from thermal error
    base_speed = np.clip((temp_error / 6.0) * 100, 10, 100)

    # Tariff-aware adjustment
    if tariff_now >= 8:
        # Peak tariff: reduce speed slightly, rely on pre-cooling
        tariff_factor = 0.80
        reason_tariff = "peak-tariff-throttle"
    elif tariff_now <= 3:
        # Off-peak: aggressive pre-cooling
        tariff_factor = 1.15
        reason_tariff = "offpeak-precool"
    else:
        tariff_factor = 1.0
        reason_tariff = "normal-tariff"

    speed = base_speed * tariff_factor

    # Pressure differential: if neighboring zone is significantly cooler,
    # reduce this zone's fan to allow passive airflow from cool zone
    if zone_temps is not None:
        other_temps = [v for k, v in zone_temps.items() if k != zone]
        if other_temps:
            avg_other = np.mean(other_temps)
            if current_temp - avg_other > 2.0:
                # We're hotter — push more air
                speed = min(speed * 1.10, 100)
            elif avg_other - current_temp > 2.5:
                # We're cooler than others — reduce, let airflow come in
                speed = max(speed * 0.75, 5)

    # Activity-based fine-tuning
    if activity == "sleeping":
        speed = min(speed, 55)          # keep quiet for sleep
    elif activity == "exercising":
        speed = max(speed, 60)          # always high when exercising

    speed = round(np.clip(speed, 0, 100), 1)
    return speed, f"{activity}/{reason_tariff}"


def run_full_simulation(df, predictions):
    """
    Run the smart controller over the full 24-hour dataset.
    Returns enriched DataFrame with smart_fan_speed and cost columns.
    """
    records = []
    # Battery state (kWh capacity=2kWh, 50% initial)
    battery_kwh = 1.0
    battery_cap = 2.0
    battery_efficiency = 0.92

    for zone in ZONES:
        z = df[df["zone"] == zone].copy().reset_index(drop=True)
        z["timestamp"] = pd.to_datetime(z["timestamp"])

        pred_30 = predictions[zone].get(30, z["temperature_c"].values)

        for i, row in z.iterrows():
            hour = row["timestamp"].hour
            tariff = TARIFF[hour]

            # Zone temps at this timestep for pressure differential
            zone_temps_now = {}
            for other in ZONES:
                other_z = df[df["zone"] == other]
                other_row = other_z.iloc[min(i, len(other_z) - 1)]
                zone_temps_now[other] = other_row["temperature_c"]

            pred_temp = float(pred_30[min(i, len(pred_30) - 1)])

            smart_speed, reason = compute_smart_fan_speed(
                current_temp=row["temperature_c"],
                predicted_30min=pred_temp,
                zone=zone,
                hour=hour,
                tariff_now=tariff,
                occupancy=row["occupancy"],
                zone_temps=zone_temps_now,
            )

            naive_speed = row["naive_fan_speed_pct"]

            # Energy in kWh for this 10-minute interval
            interval_h = 10 / 60.0
            smart_energy = fan_watts(smart_speed) * interval_h / 1000.0
            naive_energy = fan_watts(naive_speed) * interval_h / 1000.0

            # Battery logic: charge off-peak, discharge peak
            if tariff <= 3 and battery_kwh < battery_cap:
                # Charge 50W during off-peak
                charge = min(0.05 * interval_h * battery_efficiency, battery_cap - battery_kwh)
                battery_kwh += charge
                effective_tariff = tariff * 0.5   # partially battery-powered
            elif tariff >= 8 and battery_kwh > 0.2:
                # Discharge during peak
                discharge = min(smart_energy, battery_kwh * battery_efficiency)
                battery_kwh -= discharge / battery_efficiency
                effective_tariff = tariff * max(0.3, 1 - discharge / (smart_energy + 1e-9))
            else:
                effective_tariff = tariff

            smart_cost = smart_energy * effective_tariff
            naive_cost = naive_energy * tariff

            activity = get_activity(hour)

            records.append({
                "timestamp": row["timestamp"],
                "zone": zone,
                "temperature_c": row["temperature_c"],
                "humidity_pct": row["humidity_pct"],
                "occupancy": row["occupancy"],
                "lux": row["lux"],
                "tariff_inr_kwh": tariff,
                "predicted_temp_30min": round(pred_temp, 2),
                "smart_fan_speed_pct": smart_speed,
                "naive_fan_speed_pct": naive_speed,
                "smart_energy_kwh": round(smart_energy, 6),
                "naive_energy_kwh": round(naive_energy, 6),
                "smart_cost_inr": round(smart_cost, 5),
                "naive_cost_inr": round(naive_cost, 5),
                "battery_kwh": round(battery_kwh, 4),
                "activity": activity,
                "control_reason": reason,
            })

    return pd.DataFrame(records)


def compute_savings(sim_df):
    """Summarize energy and cost savings."""
    total_smart_cost = sim_df["smart_cost_inr"].sum()
    total_naive_cost = sim_df["naive_cost_inr"].sum()
    total_smart_kwh = sim_df["smart_energy_kwh"].sum()
    total_naive_kwh = sim_df["naive_energy_kwh"].sum()
    savings_pct = (1 - total_smart_cost / total_naive_cost) * 100

    return {
        "smart_cost_inr": round(total_smart_cost, 3),
        "naive_cost_inr": round(total_naive_cost, 3),
        "smart_energy_kwh": round(total_smart_kwh, 4),
        "naive_energy_kwh": round(total_naive_kwh, 4),
        "savings_pct": round(savings_pct, 2),
    }
