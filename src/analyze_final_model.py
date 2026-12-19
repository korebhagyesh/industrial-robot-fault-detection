import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib


# =====================================
# 1. LOAD TRAINED MODEL
# =====================================

bundle = joblib.load(
    "models/random_forest.joblib"
)

model = bundle["model"]

features = bundle["features"]

thresholds = bundle["thresholds"]


# =====================================
# 2. LOAD INDEPENDENT TEST DATA
# =====================================

test = pd.read_csv(
    "data/processed/test.csv"
)

X_test = test[features]

scores = model.predict_proba(
    X_test
)[:, 1]


# =====================================
# 3. IDENTIFY INDIVIDUAL FAULT TYPES
# =====================================

protective_stop = (
    test["Robot_ProtectiveStop"] == 1
)

grip_loss = (
    test["grip_lost"]
    .astype(str)
    .str.lower()
    .eq("true")
)

test["Fault_Type"] = np.select(
    [
        protective_stop & grip_loss,
        protective_stop,
        grip_loss
    ],
    [
        "Both Faults",
        "Protective Stop",
        "Grip Loss"
    ],
    default="Normal"
)

# Validate consistency with combined fault labels
assert (
    (protective_stop | grip_loss).astype(int)
    == test["Fault"]
).all()

print("\nFAULT TYPE DISTRIBUTION")

print(test["Fault_Type"].value_counts())


# =====================================
# 4. EVALUATE EACH FAULT TYPE
# =====================================

all_results = []

for name, threshold in thresholds.items():

    test["Predicted_Fault"] = (
        scores >= threshold
    ).astype(int)

    summary = test.groupby(
        "Fault_Type"
    ).agg(
        Observations=("Fault", "size"),
        Flagged=("Predicted_Fault", "sum")
    ).reset_index()

    summary["Flag_Rate"] = (
        summary["Flagged"]
        / summary["Observations"]
        * 100
    )

    summary["Operating_Point"] = name

    all_results.append(summary)

    print(f"\nFAULT TYPE ANALYSIS - {name}")

    print(summary.to_string(index=False))

fault_results = pd.concat(
    all_results,
    ignore_index=True
)

fault_results.to_csv(
    "results/final_fault_type_breakdown.csv",
    index=False
)


# =====================================
# 5. VISUALIZE FAULT TYPE DETECTION
# =====================================

fault_only = fault_results[
    fault_results["Fault_Type"] != "Normal"
]

chart_data = fault_only.pivot(
    index="Fault_Type",
    columns="Operating_Point",
    values="Flag_Rate"
)

chart_data.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.ylabel("Fault observations detected (%)")

plt.xlabel("Recorded fault type")

plt.title("Random Forest - Fault Type Detection")

plt.xticks(rotation=0)

plt.ylim(0, 100)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/fault_type_detection.png",
    dpi=150
)


# =====================================
# 6. FEATURE IMPORTANCE ANALYSIS
# =====================================

importance = pd.Series(
    model.feature_importances_,
    index=features,
    name="Importance"
).sort_values(ascending=False)

print("\nTOP 15 IMPORTANT SENSOR FEATURES")

print(importance.head(15))

importance.to_csv(
    "results/random_forest_feature_importance.csv"
)


# =====================================
# 7. PLOT FEATURE IMPORTANCE
# =====================================

plt.figure(figsize=(11, 7))

importance.head(15).sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.xlabel("Impurity-based feature importance")

plt.ylabel("Sensor feature")

plt.title("Random Forest - Top 15 Sensor Features")

plt.tight_layout()

plt.savefig(
    "results/feature_importance.png",
    dpi=150
)

plt.show()