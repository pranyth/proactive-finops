import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Proactive Cloud FinOps", page_icon="☁️", layout="wide")
st.title("☁️ Proactive Cloud FinOps — CoreStack Integration")
st.markdown("**PES University | UE23CS320A | Project ID: 60 | Data: CoreStack Azure Telemetry (Jul 2025 - Mar 2026)**")
st.divider()

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv("data/corestack_vm_metrics.csv", parse_dates=["timestamp"])
    p99 = df["network_percent"].quantile(0.99)
    df["network_normalized"] = (df["network_percent"] / p99 * 100).clip(0, 100)
    return df

@st.cache_data
def classify_vms(df):
    results = []
    for vm_name, group in df.groupby("resource_id"):
        cpu = group["cpu_percent"].fillna(0)
        mean_cpu = cpu.mean()
        max_cpu = cpu.max()
        std_cpu = cpu.std()
        spike_ratio = len(cpu[cpu > 20]) / len(cpu)
        spikes = group[group["cpu_percent"] > 20]
        time_pattern = False
        if len(spikes) > 5:
            hour_std = spikes["timestamp"].dt.hour.std()
            time_pattern = hour_std < 6
        if max_cpu < 5:
            vm_class = "idle"
        elif mean_cpu > 15:
            vm_class = "consistently_high"
        elif time_pattern and spike_ratio > 0.02:
            vm_class = "bursty_scheduled"
        elif std_cpu > 5 and spike_ratio > 0.05:
            vm_class = "regime_change"
        else:
            vm_class = "low_variable"
        results.append({
            "VM": vm_name,
            "Class": vm_class,
            "Mean CPU": round(mean_cpu, 2),
            "Max CPU": round(max_cpu, 2),
            "Records": len(group)
        })
    return pd.DataFrame(results)

@st.cache_data
def run_model(vm_name):
    df = pd.read_csv("data/corestack_vm_metrics.csv", parse_dates=["timestamp"])
    p99 = df["network_percent"].quantile(0.99)
    df["network_normalized"] = (df["network_percent"] / p99 * 100).clip(0, 100)
    vm = df[df["resource_id"] == vm_name].sort_values("timestamp").reset_index(drop=True)
    cpu = vm["cpu_percent"].fillna(0).values
    network = vm["network_normalized"].fillna(0).values
    timestamps = vm["timestamp"].values
    LOOKBACK = 48

    # Auto-calibrate threshold from training data only
    split = int(len(cpu) * 0.8)
    threshold = round(cpu[:split].mean() + 1.5 * cpu[:split].std(), 2)

    def make_features(cpu_s, net_s, ts_arr, lookback):
        X, y = [], []
        for i in range(lookback, len(cpu_s)):
            ts = pd.Timestamp(ts_arr[i])
            cw = cpu_s[i-lookback:i]
            nw = net_s[i-lookback:i]
            features = list(cw) + list(nw) + [
                ts.hour, ts.dayofweek,
                int(ts.dayofweek >= 5),
                ts.hour / 23.0,
                float(np.mean(cw)), float(np.max(cw)), float(np.std(cw)),
                float(np.mean(cw[-6:])), float(np.mean(cw[-12:])),
                float(np.max(cw[-6:])),
                float(np.mean(nw)), float(np.max(nw)),
                float(np.mean(nw[-6:])),
            ]
            X.append(features)
            y.append(cpu_s[i])
        return np.array(X), np.array(y)

    X_train, y_train = make_features(cpu[:split], network[:split], timestamps[:split], LOOKBACK)
    X_test, y_test = make_features(cpu[split:], network[split:], timestamps[split:], LOOKBACK)

    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 0, 100)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    proactive = sum(1 for p, a in zip(y_pred, y_test) if p > threshold and a > threshold)
    missed = sum(1 for p, a in zip(y_pred, y_test) if p <= threshold and a > threshold)
    accuracy = proactive / (proactive + missed) * 100 if (proactive + missed) > 0 else 0
    corr = round(pd.Series(cpu).corr(pd.Series(network)), 3)

    return {
        "mae": round(mae, 2), "rmse": round(rmse, 2),
        "accuracy": round(accuracy, 1),
        "proactive": proactive, "missed": missed,
        "threshold": threshold, "corr": corr,
        "y_test": y_test, "y_pred": y_pred,
        "test_timestamps": timestamps[split + LOOKBACK:],
        "train_end": timestamps[split],
    }

df = load_data()
vm_classes = classify_vms(df)

# --- Fleet Overview ---
st.subheader("📊 Fleet Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total VMs", df["resource_id"].nunique())
col2.metric("Total Records", f"{len(df):,}")
col3.metric("Date Range", f"{df['timestamp'].min().date()} → {df['timestamp'].max().date()}")
col4.metric("Cloud Provider", "Azure (CoreStack)")
st.divider()

# --- Workload Classification ---
st.subheader("🔍 Workload Classification")
col_left, col_right = st.columns([2, 3])

with col_left:
    class_counts = vm_classes["Class"].value_counts()
    colors = {
        "idle": "#5b9bd5",
        "low_variable": "#ed7d31",
        "regime_change": "#70ad47",
        "bursty_scheduled": "#ff4444",
        "consistently_high": "#ffc000"
    }
    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(
        class_counts.values,
        labels=None,
        autopct="%1.0f%%",
        colors=[colors.get(c, "gray") for c in class_counts.index],
        startangle=90,
        pctdistance=0.6
    )
    ax.legend(wedges, class_counts.index,
              loc="lower center",
              bbox_to_anchor=(0.5, -0.15),
              ncol=2, fontsize=8)
    ax.set_title("VM Distribution by Workload Type")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_right:
    st.markdown("**Prediction strategy per workload class:**")
    st.markdown("""
    - 🟢 **regime_change** — Random Forest, 48h lookback, CPU + Network, dynamic threshold
    - 🔴 **bursty_scheduled** — Time-pattern model weighted on hour/day-of-week
    - 🟠 **low_variable** — Threshold alerting only
    - 🔵 **idle** — Skipped (no prediction value)
    """)
    active = vm_classes[vm_classes["Class"].isin(["regime_change", "bursty_scheduled"])]
    st.markdown(f"**Active prediction targets: {len(active)} VMs**")
    st.dataframe(active[["VM", "Class", "Mean CPU", "Max CPU"]],
                 use_container_width=True, hide_index=True)

st.divider()

# --- Predictive Model ---
st.subheader("🤖 Predictive Model — Auto-Calibrated Per VM")
target_vms = ["cspbi-prod-ir-Europe", "cs-prod-ir-vm-india", "analytics-jump-host"]
selected_vm = st.selectbox("Select VM", target_vms)

with st.spinner(f"Training Random Forest on {selected_vm} with CPU + Network features (48h lookback)..."):
    results = run_model(selected_vm)

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("MAE", f"{results['mae']}%")
col2.metric("RMSE", f"{results['rmse']}%")
col3.metric("Proactive Accuracy", f"{results['accuracy']}%")
col4.metric("Proactive Catches", results["proactive"])
col5.metric("Auto Threshold", f"{results['threshold']}%")
col6.metric("CPU-Network Corr", results["corr"])

st.caption(
    f"⚙️ Threshold auto-calibrated from training data (mean + 1.5σ) | "
    f"Train: up to {pd.Timestamp(results['train_end']).date()} | "
    f"Test: after that"
)

fig2, ax2 = plt.subplots(figsize=(13, 4))
ax2.plot(results["test_timestamps"], results["y_test"],
         label="Actual CPU", color="steelblue", linewidth=0.8)
ax2.plot(results["test_timestamps"], results["y_pred"],
         label="Predicted CPU", color="orange", linewidth=0.8, linestyle="--")
ax2.axhline(y=results["threshold"], color="red", linestyle=":",
            linewidth=1.5, label=f"Auto Threshold ({results['threshold']}%)")
ax2.set_title(f"CPU Forecast vs Actual — {selected_vm} (Test Period)")
ax2.set_xlabel("Timestamp")
ax2.set_ylabel("CPU %")
ax2.legend()
plt.tight_layout()
st.pyplot(fig2)
plt.close()

st.divider()

# --- Multi-Metric Correlation ---
st.subheader("📡 Multi-Metric Correlation Analysis — CPU vs Network")
vm_data = df[df["resource_id"] == selected_vm].sort_values("timestamp")
corr_val = vm_data["cpu_percent"].corr(vm_data["network_normalized"])
spikes = vm_data[vm_data["cpu_percent"] > results["threshold"]]
normal = vm_data[vm_data["cpu_percent"] <= results["threshold"]]

col1, col2 = st.columns(2)
with col1:
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.bar(
        ["Normal periods", "Spike periods"],
        [normal["network_normalized"].mean(),
         spikes["network_normalized"].mean() if len(spikes) > 0 else 0],
        color=["steelblue", "tomato"]
    )
    ax3.set_ylabel("Avg Network Utilization %")
    ax3.set_title(f"Network Usage: Normal vs Spike Periods\nPearson r = {corr_val:.3f}")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

with col2:
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.scatter(vm_data["network_normalized"], vm_data["cpu_percent"],
                alpha=0.3, color="steelblue", s=5)
    ax4.axhline(y=results["threshold"], color="red", linestyle=":",
                linewidth=1, label=f"Threshold {results['threshold']}%")
    ax4.set_xlabel("Network Utilization %")
    ax4.set_ylabel("CPU %")
    ax4.set_title(f"CPU vs Network Scatter — {selected_vm}\nr = {corr_val:.3f}")
    ax4.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()

st.divider()

# --- Telemetry Explorer ---
st.subheader("📈 Telemetry Explorer")
col_l, col_r = st.columns([3, 1])
with col_r:
    all_vms = sorted(df["resource_id"].unique())
    explorer_vm = st.selectbox("VM", all_vms, key="explorer")
    metric = st.selectbox("Metric", ["cpu_percent", "network_normalized"])
    days = st.slider("Days to display", 7, 180, 30)

with col_l:
    vm_exp = df[df["resource_id"] == explorer_vm].sort_values("timestamp").tail(days * 24)
    dyn_thresh = vm_exp["cpu_percent"].mean() + 1.5 * vm_exp["cpu_percent"].std()
    fig5, ax5 = plt.subplots(figsize=(10, 3))
    ax5.plot(vm_exp["timestamp"], vm_exp[metric], color="steelblue", linewidth=0.7)
    if metric == "cpu_percent":
        ax5.axhline(y=dyn_thresh, color="red", linestyle=":",
                    linewidth=1, label=f"Dynamic threshold ({dyn_thresh:.1f}%)")
        ax5.legend(fontsize=8)
    ax5.set_title(f"{explorer_vm} — {metric} (last {days} days)")
    ax5.set_xlabel("Date")
    ax5.set_ylabel(metric)
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close()

st.divider()
st.caption("Proactive Cloud FinOps | PES University Capstone 2025 | CoreStack Industry Partner")
