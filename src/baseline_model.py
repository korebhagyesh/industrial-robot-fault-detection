import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier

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
# 2. SELECT INPUT FEATURES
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

magnitude_sources = (
    current_columns
    + speed_columns
    + ["Tool_current"]
)

magnitude_features = [
    f"{column}_abs"
    for column in magnitude_sources
]

rolling_features = []

for column in magnitude_features:

    rolling_features.extend([
        f"{column}_rolling_mean",
        f"{column}_rolling_std"
    ])

features = (
    raw_features
    + magnitude_features
    + rolling_features
)

X_train = train[features]

y_train = train["Fault"]

X_val = validation[features]

y_val = validation["Fault"]

print("Training shape:", X_train.shape)

print("Validation shape:", X_val.shape)


# =====================================
# 3. TRAIN BASELINE MODEL
# =====================================

model = DummyClassifier(
    strategy="most_frequent"
)

model.fit(X_train, y_train)


# =====================================
# 4. MAKE VALIDATION PREDICTIONS
# =====================================

y_pred = model.predict(X_val)


# =====================================
# 5. EVALUATE MODEL PERFORMANCE
# =====================================

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    y_pred
)

print("\nBASELINE VALIDATION RESULTS")

print(f"Accuracy: {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall: {recall:.4f}")

print(f"F1-score: {f1:.4f}")

print(
    f"Balanced accuracy: {balanced_accuracy:.4f}"
)


# =====================================
# 6. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")

print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fault"]
)

display.plot(cmap="Blues")

plt.title("Majority-Class Baseline - Validation")

plt.tight_layout()

plt.savefig(
    "results/baseline_confusion_matrix.png",
    dpi=150
)


# =====================================
# 7. SAVE PERFORMANCE METRICS
# =====================================

metrics = pd.DataFrame([{
    "Model": "Majority-Class Baseline",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Balanced_Accuracy": balanced_accuracy
}])

metrics.to_csv(
    "results/baseline_metrics.csv",
    index=False
)

plt.show()