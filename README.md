# Predictive Multi-Zone IoT-Based BLDC Fan Control System with Machine Learning Energy Optimization

**Indian Patent Application No. 202611002051**

---

## Abstract

This project presents a software simulation of a patented intelligent fan control system that integrates multi-zone IoT sensor fusion, predictive thermal modeling, behavioral user profiling, and dynamic electricity tariff arbitrage — all executed on edge hardware without cloud dependency. The simulation demonstrates measurable energy savings of **40.7%** over traditional fixed-speed fan controllers, with federated learning enabling privacy-preserving model improvement across distributed edge devices.

---

## 1. Problem Statement

Conventional ceiling and table fans operate on fixed speed settings, responding only to real-time temperature readings. This creates three fundamental inefficiencies:

1. **Reactive control** — the system responds after discomfort has already occurred, rather than preventing it.
2. **Zone blindness** — rooms are treated independently, ignoring cross-zone thermal interactions and airflow dynamics.
3. **Tariff ignorance** — fans run at full speed during peak electricity pricing hours when the same thermal comfort could be achieved more cheaply by pre-cooling during off-peak periods.

In Indian households and offices, BLDC fans account for a significant share of domestic electricity consumption. With time-of-day tariffs becoming standard (₹3/kWh off-peak vs. ₹8/kWh peak), an intelligent controller can substantially reduce bills without sacrificing comfort.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Edge Node (ESP32)                        │
│                                                                 │
│  ┌───────────────┐    ┌──────────────────┐    ┌─────────────┐  │
│  │ Sensor Layer  │───▶│ Thermal Prediction│───▶│ Fan Control │  │
│  │ SHT31 Temp/RH │    │ GBR Model (ML)   │    │ BLDC Driver │  │
│  │ PIR Occupancy │    │ 30/60/120/240min │    │ 0–100% PWM  │  │
│  │ TSL2561 Lux   │    └──────────────────┘    └─────────────┘  │
│  └───────────────┘              │                               │
│                                 ▼                               │
│                    ┌────────────────────────┐                   │
│                    │   Zone Coordinator     │                   │
│                    │  - Pressure differntl  │                   │
│                    │  - Behavioral profile  │                   │
│                    │  - Tariff arbitrage    │                   │
│                    │  - Battery management  │                   │
│                    └────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────┘
         │                     │                     │
    Zone 1 (Bedroom)   Zone 2 (Living Room)   Zone 3 (Office)
         │                     │                     │
         └─────────────────────┴─────────────────────┘
                               │
              ┌────────────────▼─────────────────┐
              │   Federated Learning Aggregator   │
              │   FedAvg — weights only, no data  │
              └───────────────────────────────────┘
```

---

## 3. Novel Features (Patent Claims)

The following six innovations are claimed in Indian Patent Application No. 202611002051:

1. **Predictive Thermal Proactivity** — The system predicts zone temperatures 30, 60, 120, and 240 minutes ahead using a Gradient Boosting Regressor trained on historical sensor data, enabling fan speed adjustments *before* discomfort arises.

2. **Multi-Zone Pressure Differential Coordination** — When one zone is significantly warmer than adjacent zones, the controller actively manages airflow pressure gradients: the warmer zone increases fan speed while the cooler zone reduces it to promote passive cross-zone heat exchange.

3. **Behavioral Learning and User Profiling** — The system maintains a schedule-based activity model (sleeping, working, exercising, idle) with distinct temperature comfort targets per activity. Fan behavior adapts dynamically to match physiological needs — quieter during sleep, more aggressive during exercise.

4. **Dynamic Energy Arbitrage with Pre-Cooling** — Leveraging real-time time-of-day electricity tariffs, the controller schedules aggressive pre-cooling during off-peak hours (₹3/kWh) to build thermal inertia, then throttles fan speed during peak hours (₹8/kWh), significantly reducing electricity costs.

5. **Home Battery Integration** — A simulated 2 kWh home battery is charged during off-peak hours and discharged to power fans during peak tariff windows, further reducing the effective electricity cost during high-demand periods.

6. **Privacy-Preserving Federated Learning** — Model improvement across multiple zones or households is achieved without transmitting raw sensor data. Each edge device trains locally; only model weight deltas are aggregated using the FedAvg algorithm, preserving occupancy and behavioral privacy.

---

## 4. Methodology

### 4.1 Sensor Simulation

Sensor readings are generated with realistic statistical properties:

| Sensor | Parameter | Noise Model |
|--------|-----------|-------------|
| SHT31  | Temperature (°C) | Gaussian σ=0.3 |
| SHT31  | Relative Humidity (%) | Gaussian σ=1.2 |
| PIR    | Occupancy (0/1) | Bernoulli with hourly probability |
| TSL2561 | Illuminance (lux) | Multiplicative uniform cloud factor |

Readings are generated at 10-minute intervals across a 24-hour period per zone.

### 4.2 Thermal Prediction Model

A Gradient Boosting Regressor (scikit-learn) is trained independently for each zone-horizon combination (3 zones × 4 horizons = 12 models). Feature engineering includes sinusoidal time encodings, lag features, and rolling statistics.

**Training configuration:**
- n_estimators: 120
- max_depth: 4
- learning_rate: 0.08
- Subsample: 0.85
- Train/test split: 80/20 (time-ordered)

### 4.3 Fan Speed Control Logic

The optimal fan speed is computed as:

```
base_speed = clip((predicted_30min - comfort_target) / 6.0 × 100, 10, 100)
adjusted_speed = base_speed × tariff_factor × pressure_differential_factor
final_speed = activity_constrained(adjusted_speed)
```

Where `tariff_factor` is 0.80 during peak and 1.15 during off-peak hours.

### 4.4 Federated Learning

Each of the 3 zone devices trains a local SGDRegressor for 3 epochs per federated round. Only the model coefficients and intercept are transmitted to the aggregator. FedAvg computes the mean across all device weights:

```
w_global = (1/N) × Σ w_i
```

5 federated rounds are simulated. No raw sensor readings leave the device at any point.

---

## 5. Experimental Results

### 5.1 Thermal Prediction Accuracy (MAE in °C)

| Zone | 30 min | 60 min | 120 min | 240 min |
|------|--------|--------|---------|---------|
| Bedroom     | 1.04 | 1.77 | 0.85 | 1.70 |
| Living Room | 0.97 | 2.02 | 1.20 | 1.00 |
| Office      | 0.45 | 0.99 | 0.88 | 0.99 |

The office zone shows the lowest prediction error due to its regular 9-to-5 occupancy schedule.

### 5.2 Energy and Cost Savings

| Metric | Naive System | Smart System | Saving |
|--------|-------------|-------------|--------|
| Daily cost (₹) | ₹5.686 | ₹3.372 | **40.7%** |
| Energy (kWh) | 0.9281 | 0.7569 | **18.4%** |

The 40.7% cost saving exceeds the energy reduction because the smart system shifts consumption toward low-tariff windows, compounding the benefit.

### 5.3 Fan Speed by Activity State (All Zones, Average)

| Activity | Avg Fan Speed |
|----------|---------------|
| Sleeping  | 7.0% |
| Working   | 34.4% |
| Exercising | 27.8% |
| Idle       | 21.6% |

The sleeping profile shows significantly reduced fan speed to minimize noise and avoid cold drafts, consistent with sleep comfort research.

### 5.4 Federated Learning Convergence

| Zone | Round 1 MAE | Round 5 MAE | Improvement |
|------|-------------|-------------|-------------|
| Bedroom | 0.7512 | 0.3280 | 56.3% |
| Office  | 0.4700 | 0.2390 | 49.1% |

---

## 6. Project Structure

```
bldc-fan-control-system/
├── main.py                          ← Single entry point; run this
├── README.md
├── requirements.txt
│
├── data/
│   ├── generate_dataset.py          ← SHT31/PIR/TSL2561 simulation
│   └── sensor_data.csv              ← Generated after first run
│
├── simulation/
│   ├── thermal_model.py             ← GBR training + prediction engine
│   └── zone_controller.py           ← Fan control, arbitrage, battery
│
├── federated/
│   └── federated_learning.py        ← FedAvg simulation (3 devices)
│
├── dashboard/
│   └── visualize.py                 ← 8-panel matplotlib dashboard
│
├── models/
│   └── *.pkl                        ← 12 trained models (post-run)
│
└── output/
    ├── dashboard.png                ← Visualization (post-run)
    └── simulation_results.csv       ← Full simulation log (post-run)
```

---

## 7. How to Run

### Requirements

- Python 3.10 or higher
- Windows, macOS, or Linux

### Installation

```bash
# Clone or extract the project folder
cd bldc-fan-control-system

# Install dependencies
pip install -r requirements.txt

# Run everything
python main.py
```

The script will automatically:
1. Generate the 432-record sensor dataset
2. Train 12 ML models (one per zone-horizon)
3. Run the full 24-hour simulation
4. Execute federated learning across 3 virtual devices
5. Render and save the dashboard to `output/dashboard.png`
6. Print a complete results summary to the terminal

---

## 8. Future Work

1. **Hardware Prototype** — Deploy on actual ESP32-S3 microcontrollers with SHT31 sensors and commercial BLDC fan modules. The edge ML model (GBR) can be exported via ONNX for on-device inference.

2. **Real-Time MQTT Integration** — Replace the simulated sensor stream with live MQTT topic subscriptions from real ESP32 nodes, enabling live dashboard monitoring.

3. **LSTM Temporal Model** — Replace the GBR with a sequence-to-sequence LSTM to better capture temporal autocorrelation in temperature dynamics, potentially improving MAE to the ±0.2°C design target.

4. **Occupancy Camera Fusion** — Supplement PIR sensors with lightweight MobileNet-based occupancy counting for finer-grained presence detection (e.g., distinguish 1 vs 3 occupants).

5. **Smart Grid API Integration** — Connect to DISCOM (Distribution Company) APIs to receive live real-time tariff signals rather than using the fixed hourly schedule simulated here.

6. **Solar PV Coordination** — Extend the battery arbitrage module to account for rooftop solar generation forecasts, allowing fan operation to be preferentially scheduled during solar surplus periods.

---

## References

- Indian Patent Application No. 202611002051 — *Predictive Multi-Zone IoT-Based BLDC Fan Control System with Machine Learning Energy Optimization*
- Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
- McMahan, H.B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017. (FedAvg)
- Bureau of Energy Efficiency, India — BLDC Fan Energy Performance Standards, 2023.

---

*Simulation built entirely in Python. All computation is local — no external APIs, no cloud services, no hardware required.*
