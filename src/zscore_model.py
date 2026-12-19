import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================
# 1. LOAD TRAINING AND VALIDATION DATA
# =====================================

train = pd.read_csv("data/processed/train.csv")

validation = pd.read_csv(
    "data/processed/validation.csv"
)


# =====================================
# 2. SELECT ORIGINAL SENSOR FEATURES
# =====================================

features = (
    [f"Current_J{i}" for i in range(6)]
    + [f"Temperature_J{i}" for i in range(6)]
    + [f"Speed_J{i}" for i in range(6)]
    + ["Tool_current"]
)


# =====================================
# 3. LEARN NORMAL SENSOR BEHAVIOUR
# =====================================

normal_train = train.loc[
    train["Fault"] == 0,
    features
]

sensor_mean = normal_train.mean()

sensor_std = normal_train.std(ddof=0)

# Exclude constant or nearly constant features
active_features = sensor_std[
    sensor_std > 1e-12
].index.tolist()

print("Active sensor features:")

print(len(active_features))


# =====================================
# 4. CALCULATE VALIDATION Z-SCORES
# =====================================

X_val = validation[active_features]

y_val = validation["Fault"]

z_scores = (
    (
        X_val
        - sensor_mean[active_features]
    )
    / sensor_std[active_features]
).abs()

# Highest deviation across all sensors
anomaly_scores = z_scores.max(axis=1)


# =====================================
# 5. EVALUATE DIFFERENT THRESHOLDS
# =====================================

results = []

thresholds = [
    value / 2 for value in range(2, 17)
]

for threshold in thresholds:

    # Classify unusually large deviations as faults
    y_pred = (
        anomaly_scores >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_val, y_pred
        )
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")

print(results_df.to_string(index=False))


# =====================================
# 6. SELECT BEST VALIDATION THRESHOLD
# =====================================

best = results_df.sort_values(
    ["F1", "Recall", "Threshold"],
    ascending=[False, False, True]
).iloc[0]

best_threshold = best["Threshold"]

print("\nBEST VALIDATION THRESHOLD")

print(best)

# Predict using selected threshold
best_predictions = (
    anomaly_scores >= best_threshold
).astype(int)


# =====================================
# 7. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_val,
    best_predictions,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fault"]
)

display.plot(cmap="Blues")

plt.title(
    f"Z-Score Fault Detection - Threshold {best_threshold}"
)

plt.tight_layout()

plt.savefig(
    "results/zscore_confusion_matrix.png",
    dpi=150
)


# =====================================
# 8. SAVE RESULTS
# =====================================

results_df.to_csv(
    "results/zscore_threshold_metrics.csv",
    index=False
)

sensor_mean.to_csv(
    "results/zscore_training_mean.csv"
)

sensor_std.to_csv(
    "results/zscore_training_std.csv"
)

# =====================================
# 9. FALSE ALARM ANALYSIS
# =====================================

false_positive_mask = (
    (y_val == 0)
    &
    (best_predictions == 1)
)

# Identify highest Z-score sensor
dominant_sensors = z_scores.loc[
    false_positive_mask
].idxmax(axis=1)

false_alarm_counts = dominant_sensors.value_counts()

print("\nSENSORS CONTRIBUTING MOST TO FALSE ALARMS")

print(false_alarm_counts.head(10))


# =====================================
# 10. NORMAL SENSOR DISTRIBUTION SHIFT
# =====================================

normal_validation = validation.loc[
    validation["Fault"] == 0,
    active_features
]

mean_shift = (
    (
        normal_validation.mean()
        - sensor_mean[active_features]
    )
    / sensor_std[active_features]
).abs()

print("\nLARGEST NORMAL SENSOR MEAN SHIFTS")

print(
    mean_shift.sort_values(
        ascending=False
    ).head(10)
)


# =====================================
# 11. FALSE ALARM VISUALIZATION
# =====================================

plt.figure(figsize=(10, 5))

false_alarm_counts.head(10).sort_values().plot(
    kind="barh",
    color="steelblue"
)

plt.xlabel("Number of false alarm observations")

plt.ylabel("Sensor with highest Z-score")

plt.title("Z-Score Model - False Alarm Analysis")

plt.tight_layout()

plt.savefig(
    "results/zscore_false_alarm_analysis.png",
    dpi=150
)

plt.show()