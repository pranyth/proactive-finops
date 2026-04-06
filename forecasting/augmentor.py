"""
forecasting/augmentor.py

Augments low_variable VM telemetry to regime_change quality.

Strategy:
    - Analyze real regime_change VMs to extract spike characteristics
    - Inject statistically similar SUSTAINED spike patterns into low_variable VMs
    - Preserve the VM's original baseline behavior
    - Output augmented dataset ready for model training

Mentor requirement:
    "Modify 46% dataset into increase/decrease using AI
     such that it becomes similar to the 6% dataset"
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

IDLE_MAX_CPU = 5.0
HIGH_MEAN_CPU = 15.0
REGIME_STD_MIN = 5.0
REGIME_SPIKE_RATIO = 0.05
BURSTY_HOUR_STD = 6.0
BURSTY_SPIKE_RATIO = 0.02


def classify_vm(group: pd.DataFrame) -> str:
    cpu = group["cpu_percent"].fillna(0)
    mean_cpu = cpu.mean()
    max_cpu = cpu.max()
    std_cpu = cpu.std()
    spike_ratio = len(cpu[cpu > 20]) / len(cpu)
    spikes = group[group["cpu_percent"] > 20]
    time_pattern = False
    if len(spikes) > 5:
        hour_std = spikes["timestamp"].dt.hour.std()
        time_pattern = hour_std < BURSTY_HOUR_STD
    if max_cpu < IDLE_MAX_CPU:
        return "idle"
    elif mean_cpu > HIGH_MEAN_CPU:
        return "consistently_high"
    elif time_pattern and spike_ratio > BURSTY_SPIKE_RATIO:
        return "bursty_scheduled"
    elif std_cpu > REGIME_STD_MIN and spike_ratio > REGIME_SPIKE_RATIO:
        return "regime_change"
    else:
        return "low_variable"


def extract_spike_profile(df: pd.DataFrame, regime_vms: list) -> dict:
    spike_magnitudes = []
    for vm_name in regime_vms:
        vm = df[df["resource_id"] == vm_name].sort_values("timestamp")
        cpu = vm["cpu_percent"].fillna(0).values
        threshold = cpu.mean() + 1.5 * cpu.std()
        in_spike = False
        spike_start = 0
        for i, val in enumerate(cpu):
            if not in_spike and val > threshold:
                in_spike = True
                spike_start = i
            elif in_spike and val <= threshold:
                in_spike = False
                magnitude = cpu[spike_start:i].max()
                spike_magnitudes.append(magnitude)

    profile = {
        "mean_magnitude": np.mean(spike_magnitudes) if spike_magnitudes else 35,
        "std_magnitude": np.std(spike_magnitudes) if spike_magnitudes else 10,
    }
    logger.info(f"Spike profile: magnitude={profile['mean_magnitude']:.1f}%")
    return profile


def augment_vm(
    vm_df: pd.DataFrame,
    spike_profile: dict,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Inject 3-5 realistic sustained workload bursts into a low_variable VM.
    Each burst lasts 24-72 hours with a smooth ramp-up and ramp-down.
    Large minimum gap between bursts ensures clean baseline periods.
    """
    rng = np.random.RandomState(random_seed)
    df = vm_df.copy().sort_values("timestamp").reset_index(drop=True)
    cpu = df["cpu_percent"].fillna(0).values
    n = len(cpu)

    # Only inject 3-5 bursts total across the full timeline
    n_bursts = rng.randint(3, 6)

    # Each burst: 24-72 hours long
    burst_duration_min = 24
    burst_duration_max = 72

    # Minimum gap between bursts: 10 days worth of hours
    min_gap = 240

    burst_starts = []
    attempts = 0
    while len(burst_starts) < n_bursts and attempts < 2000:
        pos = rng.randint(burst_duration_max, n - burst_duration_max)
        overlap = any(
            abs(pos - s) < (burst_duration_max + min_gap)
            for s in burst_starts
        )
        if not overlap:
            burst_starts.append(pos)
        attempts += 1

    for start in burst_starts:
        duration = rng.randint(burst_duration_min, burst_duration_max)
        magnitude = min(90, max(25, rng.normal(
            spike_profile["mean_magnitude"],
            spike_profile["std_magnitude"]
        )))

        for j in range(duration):
            if start + j >= n:
                break
            progress = j / duration
            # Smooth ramp up (30%) → hold (40%) → ramp down (30%)
            if progress < 0.3:
                factor = progress / 0.3
            elif progress < 0.7:
                factor = 1.0
            else:
                factor = (1.0 - progress) / 0.3

            cpu[start + j] = min(100, cpu[start + j] + magnitude * factor)

    df["cpu_percent"] = np.round(cpu, 2)
    df["augmented"] = True
    return df


def augment_dataset(
    df: pd.DataFrame,
    output_path: str = "data/augmented_vm_metrics.csv"
) -> pd.DataFrame:
    """
    Augment full dataset. Low_variable VMs get sustained burst injection.
    Idle and regime_change VMs kept as-is.
    """
    logger.info("Starting dataset augmentation...")

    classifications = {}
    for vm_name, group in df.groupby("resource_id"):
        classifications[vm_name] = classify_vm(group)

    class_counts = pd.Series(classifications).value_counts()
    logger.info(f"VM classifications:\n{class_counts}")

    regime_vms = [vm for vm, c in classifications.items() if c == "regime_change"]
    spike_profile = extract_spike_profile(df, regime_vms)

    augmented_dfs = []
    for vm_name, group in df.groupby("resource_id"):
        vm_class = classifications[vm_name]
        group = group.copy()
        group["workload_class"] = vm_class

        if vm_class == "low_variable":
            group["augmented"] = False
            augmented = augment_vm(group, spike_profile,
                                   random_seed=hash(vm_name) % 1000)
            augmented["workload_class"] = "regime_change"
            augmented_dfs.append(augmented)
        else:
            group["augmented"] = False
            augmented_dfs.append(group)

    result = pd.concat(augmented_dfs, ignore_index=True)
    result = result.sort_values(["resource_id", "timestamp"]).reset_index(drop=True)
    result.to_csv(output_path, index=False)

    orig_spikes = len(df[df["cpu_percent"] > 20])
    aug_spikes = len(result[result["cpu_percent"] > 20])
    logger.info(f"Spike events: {orig_spikes} → {aug_spikes}")
    logger.info(f"Saved: {output_path} ({len(result)} records)")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = pd.read_csv("data/corestack_vm_metrics.csv", parse_dates=["timestamp"])
    augmented = augment_dataset(df)
    print(f"\nDone. {len(augmented)} total records.")
    print(augmented.groupby("workload_class")["resource_id"].nunique())
