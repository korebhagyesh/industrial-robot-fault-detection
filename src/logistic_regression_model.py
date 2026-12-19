import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
# 1. LOAD DATASETS
# =====================================

train = pd.read_csv("data/processed/train.csv")

validation = pd.read_csv(
    "data/processed/validation.csv"
)

y_train = train["Fault"]

y_val = validation["Fault"]


# =====================================
# 2. DEFINE FEATURE GROUPS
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

engineered_features = (
    raw_features
    + magnitude_features
    + rolling_features
)

no_temperature_features = [
    feature
    for feature in engineered_features
    if not feature.startswith("Temperature")
]


# =====================================
# 3. DEFINE EXPERIMENTS
# =====================================

experiments = {
    "Raw_19": raw_features,
    "Engineered_58": engineered_features,
    "No_Temperature_52": no_temperature_features
}

thresholds = [
    value / 100
    for value in range(5, 100, 5)
]

all_results = []

best_results = []

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)


# =====================================
# 4. TRAIN LOGISTIC REGRESSION
# =====================================

for ax, (name, features) in zip(
    axes, experiments.items()
):

    print(f"\nTRAINING EXPERIMENT: {name}")

    X_train = train[features]

    X_val = validation[features]

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    # Score for the fault class
    val_scores = model.predict_proba(X_val)[:, 1]

    ap = average_precision_score(
        y_val,
        val_scores
    )

    experiment_results = []


    # =====================================
    # 5. THRESHOLD OPTIMIZATION
    # =====================================

    for threshold in thresholds:

        predictions = (
            val_scores >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        result = {
            "Model": name,
            "Features": len(features),
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions,
                zero_division=0
            ),
            "F1": f1_score(
                y_val, predictions,
                zero_division=0
            ),
            "Balanced_Accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "False_Positive_Rate": fp / (fp + tn),
            "Average_Precision": ap
        }

        experiment_results.append(result)

        all_results.append(result)


    # =====================================
    # 6. SELECT BEST VALIDATION THRESHOLD
    # =====================================

    results_df = pd.DataFrame(
        experiment_results
    )

    best = results_df.sort_values(
        ["F1", "False_Positive_Rate"],
        ascending=[False, True]
    ).iloc[0]

    best_results.append(best.to_dict())

    best_predictions = (
        val_scores >= best["Threshold"]
    ).astype(int)

    cm = confusion_matrix(
        y_val,
        best_predictions,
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

    ax.set_title(name)


# =====================================
# 7. COMPARE EXPERIMENTS
# =====================================

summary = pd.DataFrame(best_results)

print("\nLOGISTIC REGRESSION VALIDATION COMPARISON")

print(
    summary[[
        "Model",
        "Features",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "False_Positive_Rate",
        "Average_Precision"
    ]].to_string(index=False)
)


# =====================================
# 8. SAVE RESULTS
# =====================================

pd.DataFrame(all_results).to_csv(
    "results/logistic_threshold_metrics.csv",
    index=False
)

summary.to_csv(
    "results/logistic_best_metrics.csv",
    index=False
)

fig.suptitle(
    "Logistic Regression - Feature Group Comparison"
)

plt.tight_layout()

plt.savefig(
    "results/logistic_comparison.png",
    dpi=150
)

plt.show()