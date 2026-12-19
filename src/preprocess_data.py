import pandas as pd
from pathlib import Path


# =====================================
# 1. LOAD ORIGINAL DATASET
# =====================================

df = pd.read_excel("data/raw/dataset_02052023.xlsx")

print("Original dataset shape:", df.shape)


# =====================================
# 2. STANDARDIZE COLUMN NAMES
# =====================================

df.columns = df.columns.str.strip()

# Correct inconsistent sensor column name
df = df.rename(columns={
    "Temperature_T0": "Temperature_J0"
})


# =====================================
# 3. CLEAN TIMESTAMPS
# =====================================

cleaned_timestamps = (
    df["Timestamp"]
    .astype("string")
    .str.strip()
    .str.strip('"')
    .str.strip()
)

df["Timestamp"] = pd.to_datetime(
    cleaned_timestamps,
    format="ISO8601",
    errors="coerce",
    utc=True
)

# Organize data in chronological order
df = df.sort_values("Timestamp").reset_index(drop=True)


# =====================================
# 4. IDENTIFY RECORDING BLOCKS
# =====================================

gap_seconds = df["Timestamp"].diff().dt.total_seconds()

df["Recording_Block"] = (
    (gap_seconds > 60).cumsum() + 1
)


# =====================================
# 5. SELECT SENSOR FEATURES
# =====================================

current_columns = [
    f"Current_J{i}" for i in range(6)
]

temperature_columns = [
    f"Temperature_J{i}" for i in range(6)
]

speed_columns = [
    f"Speed_J{i}" for i in range(6)
]

sensor_columns = (
    current_columns
    + temperature_columns
    + speed_columns
    + ["Tool_current"]
)

# Ensure sensor measurements are numeric
df[sensor_columns] = df[sensor_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

print("\nSelected sensor features:")
print(sensor_columns)

print("\nNumber of features:", len(sensor_columns))


# =====================================
# 6. HANDLE INCOMPLETE OBSERVATIONS
# =====================================

required_columns = sensor_columns + [
    "Timestamp",
    "cycle",
    "Robot_ProtectiveStop",
    "grip_lost"
]

# Create a complete-case baseline dataset
clean_df = df.dropna(
    subset=required_columns
).copy()

# Retain known binary fault indicator values
clean_df = clean_df[
    clean_df["Robot_ProtectiveStop"].isin([0, 1])
    & clean_df["grip_lost"].isin([True, False])
].copy()

print("\nOriginal observations:", len(df))

print("Complete observations:", len(clean_df))

print("Excluded observations:", len(df) - len(clean_df))


# =====================================
# 7. CREATE TARGET VARIABLE
# =====================================

clean_df["Fault"] = (
    (clean_df["Robot_ProtectiveStop"] == 1)
    |
    (clean_df["grip_lost"] == True)
).astype(int)


# =====================================
# 8. SEPARATE INPUTS AND TARGET
# =====================================

X = clean_df[sensor_columns]

y = clean_df["Fault"]

print("\nINPUT FEATURES SHAPE")

print(X.shape)

print("\nTARGET VARIABLE SHAPE")

print(y.shape)

print("\nFAULT DISTRIBUTION")

print(y.value_counts())

print("\nMISSING SENSOR VALUES")

print(X.isnull().sum().sum())


# =====================================
# 9. EXPORT PROCESSED DATASET
# =====================================

output_folder = Path("data/processed")

output_folder.mkdir(
    parents=True,
    exist_ok=True
)

metadata_columns = [
    "Num",
    "Timestamp",
    "cycle",
    "Recording_Block"
]

label_columns = [
    "Robot_ProtectiveStop",
    "grip_lost",
    "Fault"
]

output_columns = (
    metadata_columns
    + sensor_columns
    + label_columns
)

clean_df[output_columns].to_csv(
    output_folder / "ur3_clean.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")