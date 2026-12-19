import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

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

normal_train = train[train["Fault"] == 0]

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

quantiles = [
    0.50, 0.60, 0.70, 0.80,
    0.85, 0.90, 0.925, 0.95,
    0.975, 0.99
]

all_results = []

best_results = []

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)


# =====================================
# 4. TRAIN EACH ISOLATION FOREST MODEL
# =====================================

for ax, (name, features) in zip(
    axes, experiments.items()
):

    print(f"\nTRAINING EXPERIMENT: {name}")

    X_train = normal_train[features]

    X_val = validation[features]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    # Higher values represent more abnormal observations
    train_scores = -model.score_samples(X_train)

    val_scores = -model.score_samples(X_val)

    # Threshold-independent performance metric
    ap = average_precision_score(
        y_val,
        val_scores
    )

    experiment_results = []


    # =====================================
    # 5. THRESHOLD OPTIMIZATION
    # =====================================

    for quantile in quantiles:

        threshold = pd.Series(
            train_scores
        ).quantile(quantile)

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
            "Quantile": quantile,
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
# 7. COMPARE ALL EXPERIMENTS
# =====================================

summary = pd.DataFrame(best_results)

print("\nISOLATION FOREST VALIDATION COMPARISON")

print(
    summary[[
        "Model",
        "Features",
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
    "results/isolation_forest_threshold_metrics.csv",
    index=False
)

summary.to_csv(
    "results/isolation_forest_best_metrics.csv",
    index=False
)

fig.suptitle(
    "Isolation Forest - Feature Group Comparison"
)

plt.tight_layout()

plt.savefig(
    "results/isolation_forest_comparison.png",
    dpi=150
)

plt.show()