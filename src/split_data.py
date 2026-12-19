import pandas as pd
from pathlib import Path


# =====================================
# 1. LOAD FEATURE DATASET
# =====================================

df = pd.read_csv(
    "data/processed/ur3_features.csv"
)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    format="ISO8601",
    utc=True
)

df = df.sort_values("Timestamp")


# =====================================
# 2. SEPARATE RECORDING BLOCKS
# =====================================

development = df[
    df["Recording_Block"] == 1
].copy()

test = df[
    df["Recording_Block"] == 2
].copy()


# =====================================
# 3. ORDER OPERATION CYCLES
# =====================================

cycles = (
    development.groupby("cycle")["Timestamp"]
    .min()
    .sort_values()
    .index
    .tolist()
)

# First 80% of cycles for training
split_position = int(len(cycles) * 0.8)

train_cycles = cycles[:split_position]

validation_cycles = cycles[split_position:]


# =====================================
# 4. CREATE TRAINING AND VALIDATION SETS
# =====================================

train = development[
    development["cycle"].isin(train_cycles)
].copy()

validation = development[
    development["cycle"].isin(validation_cycles)
].copy()


# =====================================
# 5. VALIDATE THE DATA SPLIT
# =====================================

# Check that the same cycles are not shared
assert set(train_cycles).isdisjoint(
    validation_cycles
)

# Check chronological separation
assert train["Timestamp"].max() < (
    validation["Timestamp"].min()
)

assert validation["Timestamp"].max() < (
    test["Timestamp"].min()
)

# Check total observation count
assert len(train) + len(validation) + len(test) == len(df)

print("\nDATA SPLIT VALIDATION PASSED")


# =====================================
# 6. DISPLAY DATASET STATISTICS
# =====================================

datasets = {
    "Training": train,
    "Validation": validation,
    "Testing": test
}

for name, dataset in datasets.items():

    # Verify both classes are present
    assert set(dataset["Fault"].unique()) == {0, 1}

    print(f"\n{name.upper()} DATASET")

    print("Observations:", len(dataset))

    print(
        "Operation cycles:",
        dataset["cycle"].nunique()
    )

    print("Fault distribution:")

    print(dataset["Fault"].value_counts())


# =====================================
# 7. SAVE THE DATASETS
# =====================================

output_folder = Path("data/processed")

train.to_csv(
    output_folder / "train.csv",
    index=False
)

validation.to_csv(
    output_folder / "validation.csv",
    index=False
)

test.to_csv(
    output_folder / "test.csv",
    index=False
)

print("\nAll datasets saved successfully!")