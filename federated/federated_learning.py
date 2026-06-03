"""
Privacy-Preserving Federated Learning Simulation
Simulates 3 edge devices (one per zone) each training locally.
Only model weights (not raw sensor data) are shared.
Aggregated using FedAvg algorithm.
Patent Reference: Indian Patent Application No. 202611002051
"""

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import copy

ZONES = ["bedroom", "living_room", "office"]
N_ROUNDS = 5
LOCAL_EPOCHS = 3


def prepare_local_data(df, zone):
    z = df[df["zone"] == zone].copy()
    z["timestamp"] = __import__("pandas").to_datetime(z["timestamp"])
    z = z.sort_values("timestamp").reset_index(drop=True)

    hour = z["timestamp"].dt.hour
    X = np.column_stack([
        z["temperature_c"].values,
        z["humidity_pct"].values,
        z["occupancy"].values,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
    ])
    # Target: next-step temperature
    y = z["temperature_c"].shift(-1).ffill().values

    split = int(len(X) * 0.8)
    return X[:split], y[:split], X[split:], y[split:]


def train_local(X_train, y_train, global_coef, global_intercept, epochs):
    """One device trains locally, starting from global weights."""
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_train)

    model = SGDRegressor(
        loss="squared_error",
        max_iter=100,
        tol=1e-4,
        warm_start=False,
        random_state=42
    )
    # Initialize from global weights if available
    model.fit(X_s, y_train)
    if global_coef is not None:
        model.coef_ = global_coef.copy()
        model.intercept_ = global_intercept.copy()

    for _ in range(epochs):
        model.partial_fit(X_s, y_train)

    return model.coef_.copy(), model.intercept_.copy(), scaler


def federated_average(weights_list):
    """
    FedAvg: simple mean of all client weights.
    In real FL, this is weighted by local dataset size.
    """
    coefs = np.array([w[0] for w in weights_list])
    intercepts = np.array([w[1] for w in weights_list])
    return coefs.mean(axis=0), intercepts.mean(axis=0)


def run_federated_simulation(df):
    """
    Full FL simulation: N_ROUNDS of local training + aggregation.
    Returns per-round MAE for each zone.
    """
    # Prepare data per zone
    zone_data = {}
    for zone in ZONES:
        zone_data[zone] = prepare_local_data(df, zone)

    global_coef = None
    global_intercept = None

    round_results = []

    for rnd in range(1, N_ROUNDS + 1):
        local_weights = []
        round_mae = {}

        for zone in ZONES:
            X_train, y_train, X_test, y_test = zone_data[zone]

            coef, intercept, scaler = train_local(
                X_train, y_train, global_coef, global_intercept, LOCAL_EPOCHS
            )
            local_weights.append((coef, intercept))

            # Evaluate
            X_test_s = scaler.transform(X_test)
            preds = X_test_s @ coef + intercept
            mae = mean_absolute_error(y_test, preds)
            round_mae[zone] = round(mae, 4)

        # Aggregate — only weights travel, NOT raw data
        global_coef, global_intercept = federated_average(local_weights)
        round_results.append({
            "round": rnd,
            **{f"mae_{z}": round_mae[z] for z in ZONES},
        })

    return round_results, global_coef, global_intercept


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.generate_dataset import generate_all_zones
    df = generate_all_zones()
    rounds, gc, gi = run_federated_simulation(df)
    print("\n=== Federated Learning Rounds (MAE per zone) ===")
    print(f"{'Round':<8}", end="")
    for z in ZONES:
        print(f"  {z:<18}", end="")
    print()
    print("-" * 65)
    for r in rounds:
        print(f"{r['round']:<8}", end="")
        for z in ZONES:
            print(f"  {r[f'mae_{z}']:<18.4f}", end="")
        print()
    print("\nFinal global weights shape:", gc.shape)
    print("Privacy preserved: zero raw sensor data transmitted between devices.")
