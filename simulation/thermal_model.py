"""
Predictive Thermal Modeling Engine
Trains a regression model on historical sensor data and predicts temperatures
at 30, 60, 120, and 240-minute horizons per zone.
Patent Reference: Indian Patent Application No. 202611002051
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import pickle
import os

HORIZONS_MIN = [30, 60, 120, 240]
ZONES = ["bedroom", "living_room", "office"]


def build_features(df, zone):
    """
    Construct feature matrix from sensor readings for one zone.
    Features: temp, humidity, occupancy, lux, tariff, hour, hour_sin, hour_cos
    """
    z = df[df["zone"] == zone].copy()
    z["timestamp"] = pd.to_datetime(z["timestamp"])
    z = z.sort_values("timestamp").reset_index(drop=True)

    z["hour"] = z["timestamp"].dt.hour
    z["minute"] = z["timestamp"].dt.minute
    z["hour_frac"] = z["hour"] + z["minute"] / 60.0
    z["hour_sin"] = np.sin(2 * np.pi * z["hour_frac"] / 24)
    z["hour_cos"] = np.cos(2 * np.pi * z["hour_frac"] / 24)

    # Lag features (previous readings)
    z["temp_lag1"] = z["temperature_c"].shift(1).bfill()
    z["temp_lag2"] = z["temperature_c"].shift(2).bfill()
    z["temp_rolling_mean"] = z["temperature_c"].rolling(3, min_periods=1).mean()
    z["humidity_lag1"] = z["humidity_pct"].shift(1).bfill()

    feature_cols = [
        "temperature_c", "humidity_pct", "occupancy", "lux",
        "tariff_inr_kwh", "hour_sin", "hour_cos",
        "temp_lag1", "temp_lag2", "temp_rolling_mean", "humidity_lag1"
    ]

    return z, feature_cols


def train_models(df, model_dir):
    """Train one GBR model per zone per horizon. Return MAE results."""
    os.makedirs(model_dir, exist_ok=True)
    results = {}

    for zone in ZONES:
        z, feature_cols = build_features(df, zone)
        results[zone] = {}

        for horizon in HORIZONS_MIN:
            # Steps = horizon / 10-minute interval
            steps = max(1, horizon // 10)
            target = z["temperature_c"].shift(-steps).ffill()

            X = z[feature_cols].values
            y = target.values

            # 80/20 time-based split
            split = int(len(X) * 0.80)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = GradientBoostingRegressor(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                random_state=42
            )
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            mae = mean_absolute_error(y_test, preds)

            results[zone][horizon] = {
                "mae": round(mae, 4),
                "model": model,
                "scaler": scaler,
                "feature_cols": feature_cols,
            }

            # Persist model
            bundle = {"model": model, "scaler": scaler, "feature_cols": feature_cols}
            fname = os.path.join(model_dir, f"{zone}_h{horizon}.pkl")
            with open(fname, "wb") as f:
                pickle.dump(bundle, f)

    return results


def load_model(model_dir, zone, horizon):
    fname = os.path.join(model_dir, f"{zone}_h{horizon}.pkl")
    with open(fname, "rb") as f:
        return pickle.load(f)


def predict_all_horizons(df, model_dir):
    """
    Run predictions across all zones and horizons.
    Returns a nested dict: predictions[zone][horizon] = array of predicted temps
    """
    predictions = {}
    for zone in ZONES:
        z, feature_cols = build_features(df, zone)
        predictions[zone] = {}
        for horizon in HORIZONS_MIN:
            try:
                bundle = load_model(model_dir, zone, horizon)
                X = z[feature_cols].values
                X_s = bundle["scaler"].transform(X)
                preds = bundle["model"].predict(X_s)
                predictions[zone][horizon] = preds
            except FileNotFoundError:
                predictions[zone][horizon] = np.full(len(z), np.nan)
    return predictions


if __name__ == "__main__":
    from data.generate_dataset import generate_all_zones
    df = generate_all_zones()

    base = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base, "..", "models")
    results = train_models(df, model_dir)

    print("\n=== Thermal Model Training Results ===")
    print(f"{'Zone':<15} {'Horizon':>8} {'MAE (°C)':>10}")
    print("-" * 36)
    for zone in ZONES:
        for h in HORIZONS_MIN:
            mae = results[zone][h]["mae"]
            print(f"{zone:<15} {str(h)+' min':>8} {mae:>10.4f}")
