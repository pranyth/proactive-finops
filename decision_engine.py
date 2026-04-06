import pandas as pd
from datetime import datetime

# --- Config ---
CSV_PATH = "telemetry.csv"

SCALE_UP_THRESHOLD = 75      # CPU % above this = high
SCALE_DOWN_THRESHOLD = 15    # CPU % below this = low
SCALE_UP_SUSTAINED = 10      # minutes sustained before action
SCALE_DOWN_SUSTAINED = 20    # minutes sustained before action
INTERVAL_MINUTES = 5

SCALE_UP_WINDOWS = SCALE_UP_SUSTAINED // INTERVAL_MINUTES      # 2 consecutive readings
SCALE_DOWN_WINDOWS = SCALE_DOWN_SUSTAINED // INTERVAL_MINUTES  # 4 consecutive readings

# --- Instance size ladder ---
INSTANCE_SIZES = ["t2.micro", "t2.small", "t2.medium", "t2.large"]

# --- Action log ---
action_log = []

def log_action(timestamp, trigger_metric, old_size, new_size, reason):
    entry = {
        "timestamp": timestamp,
        "trigger_cpu": round(trigger_metric, 2),
        "old_instance": old_size,
        "new_instance": new_size,
        "reason": reason
    }
    action_log.append(entry)
    print(f"[{timestamp}] {reason} | CPU: {trigger_metric:.1f}% | {old_size} → {new_size}")

def run_engine():
    df = pd.read_csv(CSV_PATH, parse_dates=["timestamp"])
    print(f"Loaded {len(df)} telemetry rows\n")

    current_instance = "t2.micro"
    current_index = INSTANCE_SIZES.index(current_instance)

    # Track consecutive windows
    high_cpu_count = 0
    low_cpu_count = 0

    for i, row in df.iterrows():
        cpu = row["cpu_percent"]
        ts = row["timestamp"]

        # --- Check for sustained HIGH CPU ---
        if cpu > SCALE_UP_THRESHOLD:
            high_cpu_count += 1
            low_cpu_count = 0
        elif cpu < SCALE_DOWN_THRESHOLD:
            low_cpu_count += 1
            high_cpu_count = 0
        else:
            high_cpu_count = 0
            low_cpu_count = 0

        # --- Trigger Scale Up ---
        if high_cpu_count >= SCALE_UP_WINDOWS:
            if current_index < len(INSTANCE_SIZES) - 1:
                old = INSTANCE_SIZES[current_index]
                current_index += 1
                new = INSTANCE_SIZES[current_index]
                log_action(ts, cpu, old, new, "SCALE UP")
                high_cpu_count = 0  # reset after action

        # --- Trigger Scale Down ---
        if low_cpu_count >= SCALE_DOWN_WINDOWS:
            if current_index > 0:
                old = INSTANCE_SIZES[current_index]
                current_index -= 1
                new = INSTANCE_SIZES[current_index]
                log_action(ts, cpu, old, new, "SCALE DOWN")
                low_cpu_count = 0  # reset after action

    # --- Save action log ---
    log_df = pd.DataFrame(action_log)
    if not log_df.empty:
        log_df.to_csv("action_log.csv", index=False)
        print(f"\nTotal actions taken: {len(log_df)}")
        print(f"\nAction breakdown:")
        print(log_df["reason"].value_counts())
        print(f"\nFirst 5 actions:")
        print(log_df.head())
    else:
        print("No actions triggered.")

if __name__ == "__main__":
    run_engine()
