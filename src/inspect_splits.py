import pandas as pd


# =====================================
# 1. LOAD ENGINEERED DATASET
# =====================================

df = pd.read_csv(
    "data/processed/ur3_features.csv"
)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="ISO8601",
    utc=True
)


# =====================================
# 2. ANALYSE RECORDING BLOCKS
# =====================================

block_summary = df.groupby(
    "Recording_Block"
).agg(
    Observations=("Fault", "size"),
    Faults=("Fault", "sum"),
    Cycles=("cycle", "nunique"),
    Protective_Stops=("Robot_ProtectiveStop", "sum"),
    Grip_Losses=("grip_lost", "sum")
)

block_summary["Normal"] = (
    block_summary["Observations"]
    - block_summary["Faults"]
)

block_summary["Fault_Percentage"] = (
    block_summary["Faults"]
    / block_summary["Observations"]
    * 100
)

print("\nRECORDING BLOCK SUMMARY")

print(block_summary.to_string())


# =====================================
# 3. ANALYSE RECORDING TIMES
# =====================================

recording_times = df.groupby(
    "Recording_Block"
)["Timestamp"].agg(["min", "max"])

print("\nRECORDING START AND END TIMES")

print(recording_times.to_string())


# =====================================
# 4. ANALYSE OPERATION CYCLES
# =====================================

cycle_summary = df.groupby(
    ["Recording_Block", "cycle"]
).agg(
    Observations=("Fault", "size"),
    Faults=("Fault", "sum")
)

cycles_with_fault = (
    cycle_summary["Faults"] > 0
)

print("\nTOTAL OPERATION CYCLES")

print(len(cycle_summary))

print("\nCYCLES CONTAINING FAULT OBSERVATIONS")

print(
    cycles_with_fault
    .groupby(level="Recording_Block")
    .sum()
)

print("\nDATA SPLIT INSPECTION COMPLETED")