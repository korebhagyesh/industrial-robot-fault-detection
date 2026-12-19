import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================
# 1. LOAD TRAINING AND TEST DATA
# =====================================

train = pd.read_csv("data/processed/train.csv")

test = pd.read_csv("data/processed/test.csv")

y_train = train["Fault"]

y_test = test["Fault"]


# =====================================
# 2. DEFINE THE FROZEN FEATURE SET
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

assert len(features) == 58

X_train = train[features]

X_test = test[features]

print("Training shape:", X_train.shape)

print("Independent test shape:", X_test.shape)


# =====================================
# 3. REPRODUCE THE SELECTED MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Fit using original training data only
model.fit(X_train, y_train)

# Generate independent test scores
test_scores = model.predict_proba(X_test)[:, 1]


# =====================================
# 4. FROZEN OPERATING THRESHOLDS
# =====================================

thresholds = {
    "Primary_F1": 0.50,
    "Alternative_Recall": 0.40
}

results = []

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)


# =====================================
# 5. INDEPENDENT TEST EVALUATION
# =====================================

for ax, (name, threshold) in zip(
    axes, thresholds.items()
):

    predictions = (
        test_scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "Operating_Point": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_test, predictions
        ),
        "Precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "False_Positive_Rate": fp / (fp + tn),
        "Average_Precision": average_precision_score(
            y_test, test_scores
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    results.append(result)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Fault"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{name} | Threshold {threshold}"
    )


# =====================================
# 6. DISPLAY FINAL RESULTS
# =====================================

results_df = pd.DataFrame(results)

print("\nINDEPENDENT TEST RESULTS")

print(
    results_df[[
        "Operating_Point",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "False_Positive_Rate",
        "Average_Precision"
    ]].round(4).to_string(index=False)
)

print("\nCONFUSION MATRIX COUNTS")

print(
    results_df[[
        "Operating_Point",
        "TN", "FP", "FN", "TP"
    ]].to_string(index=False)
)

print("\nBASELINE TEST ACCURACY")

print((y_test == 0).mean())


# =====================================
# 7. SAVE TEST RESULTS
# =====================================

results_df.to_csv(
    "results/final_test_metrics.csv",
    index=False
)

fig.suptitle(
    "Random Forest - Independent Test Evaluation"
)

plt.tight_layout()

plt.savefig(
    "results/final_test_confusion_matrices.png",
    dpi=150
)


# =====================================
# 8. SAVE TRAINED MODEL
# =====================================

Path("models").mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features,
        "thresholds": thresholds
    },
    "models/random_forest.joblib"
)

print("\nTrained model saved successfully!")

plt.show()