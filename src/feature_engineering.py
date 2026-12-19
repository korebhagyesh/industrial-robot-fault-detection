import pandas as pd


# =====================================
# 1. LOAD PREPROCESSED DATASET
# =====================================

df = pd.read_csv("data/processed/ur3_clean.csv")

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="ISO8601",
    utc=True
)

df = df.sort_values("Timestamp").reset_index(drop=True)

print("Original clean observations:", len(df))


# =====================================
# 2. DEFINE SENSOR FEATURES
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

raw_features = (
    current_columns
    + temperature_columns
    + speed_columns
    + ["Tool_current"]
)


# =====================================
# 3. IDENTIFY CONTINUOUS SEGMENTS
# =====================================

time_gap = df["Timestamp"].diff().dt.total_seconds()

new_segment = (
    df["cycle"].ne(df["cycle"].shift())
    |
    df["Recording_Block"].ne(
        df["Recording_Block"].shift()
    )
    |
    df["Num"].diff().ne(1)
    |
    (time_gap > 1.5)
)

df["Segment_ID"] = new_segment.cumsum()

print("\nNumber of continuous segments:")

print(df["Segment_ID"].nunique())


# =====================================
# 4. CREATE ABSOLUTE SENSOR FEATURES
# =====================================

magnitude_sources = (
    current_columns
    + speed_columns
    + ["Tool_current"]
)

magnitude_features = []

for column in magnitude_sources:

    new_column = f"{column}_abs"

    df[new_column] = df[column].abs()

    magnitude_features.append(new_column)


# =====================================
# 5. CREATE ROLLING STATISTICAL FEATURES
# =====================================

window_size = 5

rolling_features = []

for column in magnitude_features:

    mean_column = f"{column}_rolling_mean"

    std_column = f"{column}_rolling_std"

    # Rolling mean within continuous segments
    df[mean_column] = (
        df.groupby("Segment_ID")[column]
        .transform(
            lambda x: x.rolling(
                window=window_size,
                min_periods=window_size
            ).mean()
        )
    )

    # Rolling standard deviation
    df[std_column] = (
        df.groupby("Segment_ID")[column]
        .transform(
            lambda x: x.rolling(
                window=window_size,
                min_periods=window_size
            ).std(ddof=0)
        )
    )

    rolling_features.extend([
        mean_column,
        std_column
    ])


# =====================================
# 6. SELECT FINAL FEATURES
# =====================================

all_features = (
    raw_features
    + magnitude_features
    + rolling_features
)

feature_df = df.dropna(
    subset=all_features
).copy()

X = feature_df[all_features]

y = feature_df["Fault"]

print("\nOriginal sensor features:", len(raw_features))

print("Magnitude features:", len(magnitude_features))

print("Rolling statistical features:", len(rolling_features))

print("Total features:", len(all_features))

print("\nObservations after feature engineering:")

print(len(feature_df))

print("\nExcluded incomplete windows:")

print(len(df) - len(feature_df))

print("\nFinal input shape:")

print(X.shape)

print("\nFault distribution:")

print(y.value_counts())

print("\nMissing feature values:")

print(X.isnull().sum().sum())


# =====================================
# 7. SAVE ENGINEERED DATASET
# =====================================

feature_df.to_csv(
    "data/processed/ur3_features.csv",
    index=False
)

print("\nFeature engineering completed successfully!")