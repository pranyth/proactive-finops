import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --- Config ---
CSV_PATH = "telemetry.csv"
FORECAST_HORIZON = 12   # predict 12 steps ahead = 1 hour
LOOKBACK = 36           # use last 3 hours of data to predict

def create_features(series, lookback):
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback:i])
        y.append(series[i])
    return np.array(X), np.array(y)

def run_forecaster():
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    cpu = df["cpu_percent"].values
    timestamps = df["timestamp"].values

    print(f"Total data points: {len(cpu)}")

    # --- Train/test split: train on first 25 days, test on last 5 ---
    split = int(len(cpu) * 0.83)
    train_cpu = cpu[:split]
    test_cpu = cpu[split:]
    test_timestamps = timestamps[split:]

    print(f"Training on {len(train_cpu)} points ({len(train_cpu)*5//60//24} days)")
    print(f"Testing on {len(test_cpu)} points ({len(test_cpu)*5//60//24} days)\n")

    # --- Build features ---
    X_train, y_train = create_features(train_cpu, LOOKBACK)
    X_test, y_test = create_features(test_cpu, LOOKBACK)

    # --- Train model ---
    print("Training Random Forest model (this may take 30-60 seconds)...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Training complete.\n")

    # --- Predict ---
    y_pred = model.predict(X_test)
    y_pred = np.clip(y_pred, 0, 100)

    # --- Metrics ---
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Model Performance:")
    print(f"  MAE  : {mae:.2f}%")
    print(f"  RMSE : {rmse:.2f}%")

    # --- Proactive trigger simulation ---
    print(f"\nProactive trigger simulation (threshold: 75% CPU):")
    proactive_count = 0
    reactive_count = 0

    for i in range(len(y_pred)):
        predicted = y_pred[i]
        actual = y_test[i]
        if predicted > 75 and actual > 75:
            proactive_count += 1
        elif actual > 75 and predicted <= 75:
            reactive_count += 1

    print(f"  Proactive catches (predicted AND actual > 75%): {proactive_count}")
    print(f"  Missed catches   (actual > 75%, prediction missed): {reactive_count}")
    if proactive_count + reactive_count > 0:
        accuracy = proactive_count / (proactive_count + reactive_count) * 100
        print(f"  Proactive accuracy: {accuracy:.1f}%")
    else:
        print(f"  No spike events in test window.")

    # --- Plot ---
    plot_points = 288  # 1 day worth
    plt.figure(figsize=(14, 5))
    plt.plot(test_timestamps[LOOKBACK:LOOKBACK+plot_points],
             y_test[:plot_points], label="Actual CPU",
             color="steelblue", linewidth=1)
    plt.plot(test_timestamps[LOOKBACK:LOOKBACK+plot_points],
             y_pred[:plot_points], label="Predicted CPU",
             color="orange", linewidth=1, linestyle="--")
    plt.axhline(y=75, color="red", linestyle=":",
                linewidth=1.5, label="Scale-Up Threshold (75%)")
    plt.axhline(y=15, color="green", linestyle=":",
                linewidth=1.5, label="Scale-Down Threshold (15%)")
    plt.title("Proactive Cloud FinOps: CPU Forecast vs Actual")
    plt.xlabel("Timestamp")
    plt.ylabel("CPU %")
    plt.legend()
    plt.tight_layout()
    plt.savefig("forecast_plot.png", dpi=150)
    print(f"\nPlot saved to forecast_plot.png")

if __name__ == "__main__":
    run_forecaster()
