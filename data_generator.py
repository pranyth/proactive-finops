import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

DAYS = 30
INTERVAL_MINUTES = 5
TOTAL_POINTS = (DAYS * 24 * 60) // INTERVAL_MINUTES

def generate_telemetry():
    timestamps = [
        datetime(2025, 1, 1) + timedelta(minutes=i * INTERVAL_MINUTES)
        for i in range(TOTAL_POINTS)
    ]

    cpu = []
    memory = []
    network = []
    disk = []

    # Pre-generate sustained spike events
    # Each spike: (start_index, duration_in_steps, peak_cpu)
    spike_events = []
    i = 0
    while i < TOTAL_POINTS:
        # Random spike every 200-600 steps (~17-50 hours apart)
        gap = np.random.randint(200, 600)
        i += gap
        if i < TOTAL_POINTS:
            duration = np.random.randint(6, 24)  # 30 min to 2 hours
            peak = np.random.uniform(78, 98)
            spike_events.append((i, duration, peak))

    # Build spike mask
    spike_mask = np.zeros(TOTAL_POINTS)
    for start, duration, peak in spike_events:
        for j in range(duration):
            if start + j < TOTAL_POINTS:
                # Gradual ramp up, hold, ramp down
                progress = j / duration
                if progress < 0.3:
                    spike_mask[start + j] = peak * (progress / 0.3)
                elif progress < 0.7:
                    spike_mask[start + j] = peak
                else:
                    spike_mask[start + j] = peak * ((1 - progress) / 0.3)

    for idx, ts in enumerate(timestamps):
        hour = ts.hour

        # Base CPU by time of day
        if 9 <= hour <= 18:
            base_cpu = np.random.normal(50, 8)
        elif 19 <= hour <= 23:
            base_cpu = np.random.normal(30, 6)
        else:
            base_cpu = np.random.normal(12, 4)

        # Apply spike on top of base
        final_cpu = base_cpu + spike_mask[idx]
        cpu.append(np.clip(final_cpu, 0, 100))

        # Memory follows CPU
        base_mem = 40 + (final_cpu * 0.3) + np.random.normal(0, 4)
        memory.append(np.clip(base_mem, 20, 95))

        # Network follows business hours
        if 9 <= hour <= 18:
            base_net = np.random.normal(55, 12)
        else:
            base_net = np.random.normal(18, 6)
        network.append(np.clip(base_net, 0, 100))

        # Disk grows slowly
        base_disk = 30 + (idx / TOTAL_POINTS) * 20
        disk.append(np.clip(base_disk + np.random.normal(0, 1), 0, 100))

    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_percent": [round(x, 2) for x in cpu],
        "memory_percent": [round(x, 2) for x in memory],
        "network_percent": [round(x, 2) for x in network],
        "disk_percent": [round(x, 2) for x in disk]
    })

    return df

if __name__ == "__main__":
    df = generate_telemetry()
    df.to_csv("telemetry.csv", index=False)
    print(f"Generated {len(df)} rows of telemetry data")
    spike_count = len(df[df["cpu_percent"] > 75])
    print(f"Data points above 75% CPU: {spike_count}")
    print(f"That's {spike_count * 5 / 60:.1f} hours of high CPU across 30 days")
    print(df.head(10))
    print(f"\nCPU stats:\n{df['cpu_percent'].describe()}")
