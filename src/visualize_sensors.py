import pandas as pd
import matplotlib.pyplot as plt


# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_excel("data/raw/dataset_02052023.xlsx")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()


# =====================================
# 2. TIMESTAMP CONVERSION AND VALIDATION
# =====================================

# Preserve original timestamps
df["Timestamp_raw"] = df["Timestamp"].copy()

# Clean unwanted quotation marks and whitespace
cleaned_timestamps = (
    df["Timestamp_raw"]
    .astype("string")
    .str.strip()
    .str.strip('"')
    .str.strip()
)

# Convert cleaned timestamps
df["Timestamp"] = pd.to_datetime(
    cleaned_timestamps,
    format="ISO8601",
    errors="coerce",
    utc=True
)

print("\nTIMESTAMP VALIDATION")

print("Total observations:", len(df))

print("Valid timestamps:", df["Timestamp"].notna().sum())

print("Invalid timestamps:", df["Timestamp"].isna().sum())

print("\nExamples of invalid timestamps:")

print(
    df.loc[
        df["Timestamp"].isna(),
        "Timestamp_raw"
    ].head(10)
)

# Prepare valid time-series data
time_series = (
    df.dropna(subset=["Timestamp"])
    .sort_values("Timestamp")
    .copy()
)


# =====================================
# 3. JOINT MOTOR CURRENT COMPARISON
# =====================================

# Select the first 200 observations
sample = time_series.head(200).copy()

# Calculate elapsed time in seconds
sample["Elapsed_Time"] = (
    sample["Timestamp"]
    - sample["Timestamp"].iloc[0]
).dt.total_seconds()

# Create current comparison graph
plt.figure(figsize=(12, 5))

plt.plot(
    sample["Elapsed_Time"],
    sample["Current_J0"],
    label="Joint 0"
)

plt.plot(
    sample["Elapsed_Time"],
    sample["Current_J1"],
    label="Joint 1"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Motor current (A)")
plt.title("UR3 Robot - Joint Motor Current Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save graph
plt.savefig(
    "results/joint_current_comparison.png",
    dpi=150
)


# =====================================
# 4. SIX-JOINT TEMPERATURE MONITORING
# =====================================

temperature_data = time_series.copy()

# Calculate elapsed time in minutes
temperature_data["Time_Minutes"] = (
    temperature_data["Timestamp"]
    - temperature_data["Timestamp"].iloc[0]
).dt.total_seconds() / 60

# Define temperature sensor columns
temperature_columns = [
    "Temperature_T0",
    "Temperature_J1",
    "Temperature_J2",
    "Temperature_J3",
    "Temperature_J4",
    "Temperature_J5"
]

plt.figure(figsize=(12, 6))

# Visualize all six joints
for joint, column in enumerate(temperature_columns):

    plt.plot(
        temperature_data["Time_Minutes"],
        temperature_data[column],
        marker=".",
        linestyle="none",
        markersize=2,
        label=f"Joint {joint}"
    )

plt.xlabel("Time (minutes)")
plt.ylabel("Temperature (°C)")
plt.title("UR3 Robot - Six-Joint Temperature Monitoring")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save graph
plt.savefig(
    "results/joint_temperature_monitoring.png",
    dpi=150
)


# =====================================
# 5. TIME INTERVAL AND DATA GAP ANALYSIS
# =====================================

time_data = time_series[["Timestamp"]].copy()

# Previous measurement timestamp
time_data["Previous_Timestamp"] = (
    time_data["Timestamp"].shift(1)
)

# Calculate time between consecutive records
time_data["Gap_Seconds"] = (
    time_data["Timestamp"]
    .diff()
    .dt.total_seconds()
)

print("\nMEDIAN MEASUREMENT INTERVAL")

print(
    time_data["Gap_Seconds"].median(),
    "seconds"
)

print("\nFIVE LARGEST TIME GAPS")

print(
    time_data.nlargest(5, "Gap_Seconds")
)

# Identify gaps longer than 60 seconds
large_gaps = time_data[
    time_data["Gap_Seconds"] > 60
]

print("\nNUMBER OF LARGE GAPS")

print(len(large_gaps))


# =====================================
# 6. RECORDING BLOCK ANALYSIS
# =====================================

# Create preliminary recording blocks
time_data["Recording_Block"] = (
    (time_data["Gap_Seconds"] > 60)
    .cumsum() + 1
)

print("\nOBSERVATIONS PER RECORDING BLOCK")

print(
    time_data["Recording_Block"]
    .value_counts()
    .sort_index()
)

print("\nTOTAL OBSERVATIONS IN RECORDING BLOCKS")

print(len(time_data))


# =====================================
# 7. DISPLAY ALL GRAPHS
# =====================================

# =====================================
# 7. FAULT DISTRIBUTION ANALYSIS
# =====================================

# Exclude observations with unknown fault labels
fault_data = time_series.dropna(
    subset=["Robot_ProtectiveStop", "grip_lost"]
).copy()

# Create combined fault classification
fault_data["Fault"] = (
    (fault_data["Robot_ProtectiveStop"] == 1)
    |
    (fault_data["grip_lost"] == True)
).astype(int)

# Count normal and fault observations
fault_counts = (
    fault_data["Fault"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

print("\nFAULT CLASSIFICATION DISTRIBUTION")

print(fault_counts)

# Create fault distribution chart
plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Normal", "Fault"],
    fault_counts.values,
    color=["seagreen", "tomato"]
)

# Display counts above bars
plt.bar_label(bars)

plt.xlabel("Robot Operating Condition")
plt.ylabel("Number of Observations")
plt.title("UR3 Robot - Fault Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Save graph
plt.savefig(
    "results/fault_distribution.png",
    dpi=150
)


# =====================================
# 8. DISPLAY ALL GRAPHS
# =====================================

# =====================================
# 8. NORMAL VS FAULT SENSOR COMPARISON
# =====================================

# Select Joint 0 sensor measurements
comparison = fault_data[
    ["Fault", "Current_J0", "Speed_J0"]
].copy()

# Calculate current and speed magnitudes
comparison["Abs_Current_J0"] = (
    comparison["Current_J0"].abs()
)

comparison["Abs_Speed_J0"] = (
    comparison["Speed_J0"].abs()
)

# Separate normal and fault observations
normal = comparison[comparison["Fault"] == 0]
fault = comparison[comparison["Fault"] == 1]

# Display statistical information
print("\nSENSOR COMPARISON - JOINT 0")

print(
    comparison.groupby("Fault")[
        ["Abs_Current_J0", "Abs_Speed_J0"]
    ].agg(["count", "mean", "median", "std"])
)

# Create two graphs in one figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Motor current comparison
axes[0].boxplot([
    normal["Abs_Current_J0"].dropna(),
    fault["Abs_Current_J0"].dropna()
])

axes[0].set_xticks([1, 2], ["Normal", "Fault"])
axes[0].set_title("Joint 0 - Motor Current")
axes[0].set_ylabel("Absolute current (A)")
axes[0].grid(True, alpha=0.3)

# Joint speed comparison
axes[1].boxplot([
    normal["Abs_Speed_J0"].dropna(),
    fault["Abs_Speed_J0"].dropna()
])

axes[1].set_xticks([1, 2], ["Normal", "Fault"])
axes[1].set_title("Joint 0 - Speed")
axes[1].set_ylabel("Absolute joint speed (°/s)")
axes[1].grid(True, alpha=0.3)

fig.suptitle("UR3 Robot - Normal vs Fault Sensor Behaviour")

plt.tight_layout()

plt.savefig(
    "results/normal_vs_fault_comparison.png",
    dpi=150
)


# =====================================
# 9. DISPLAY ALL GRAPHS
# =====================================

plt.show()