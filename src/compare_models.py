import pandas as pd
import matplotlib.pyplot as plt


# =====================================
# 1. LOAD VALIDATION LABELS
# =====================================

validation = pd.read_csv(
    "data/processed/validation.csv"
)

y_val = validation["Fault"]

total = len(y_val)

positives = int((y_val == 1).sum())

negatives = int((y_val == 0).sum())


# =====================================
# 2. LOAD ALL MODEL RESULTS
# =====================================

baseline = pd.read_csv(
    "results/baseline_metrics.csv"
)

baseline["Algorithm"] = "Baseline"
baseline["Feature_Group"] = "Most Frequent"

baseline["Average_Precision"] = (
    positives / total
)

zscore = pd.read_csv(
    "results/zscore_threshold_metrics.csv"
)

zscore["Algorithm"] = "Z-Score"
zscore["Feature_Group"] = "Raw_19"

isolation = pd.read_csv(
    "results/isolation_forest_threshold_metrics.csv"
)

isolation["Algorithm"] = "Isolation Forest"
isolation["Feature_Group"] = isolation["Model"]

logistic = pd.read_csv(
    "results/logistic_threshold_metrics.csv"
)

logistic["Algorithm"] = "Logistic Regression"
logistic["Feature_Group"] = logistic["Model"]

random_forest = pd.read_csv(
    "results/random_forest_threshold_metrics.csv"
)

random_forest["Algorithm"] = "Random Forest"

random_forest["Feature_Group"] = (
    random_forest["Model"]
)


# =====================================
# 3. COMBINE ALL EXPERIMENTS
# =====================================

comparison = pd.concat(
    [
        baseline,
        zscore,
        isolation,
        logistic,
        random_forest
    ],
    ignore_index=True
)

# Recover confusion matrix counts from metrics
comparison["True_Positives"] = (
    comparison["Recall"] * positives
).round().astype(int)

comparison["True_Negatives"] = (
    comparison["Accuracy"] * total
    - comparison["True_Positives"]
).round().astype(int)

comparison["False_Positives"] = (
    negatives - comparison["True_Negatives"]
)

comparison["False_Negatives"] = (
    positives - comparison["True_Positives"]
)

comparison["False_Positive_Rate"] = (
    comparison["False_Positives"] / negatives
)


# =====================================
# 4. SELECT BEST MODEL PER ALGORITHM
# =====================================

ranked = comparison.sort_values(
    ["F1", "False_Positive_Rate"],
    ascending=[False, True]
)

best_per_algorithm = (
    ranked.groupby("Algorithm", sort=False)
    .head(1)
)

display_columns = [
    "Algorithm",
    "Feature_Group",
    "Threshold",
    "Precision",
    "Recall",
    "F1",
    "False_Positive_Rate"
]

print("\nBEST CONFIGURATION PER ALGORITHM")

print(
    best_per_algorithm[display_columns]
    .round(4)
    .to_string(index=False)
)


# =====================================
# 5. SELECT OVERALL BEST F1 MODEL
# =====================================

best_f1 = ranked.iloc[0]

print("\nBEST OVERALL F1 MODEL")

print(best_f1[display_columns])


# =====================================
# 6. SELECT LOW-FALSE-ALARM MODEL
# =====================================

low_fpr = comparison[
    comparison["False_Positive_Rate"] <= 0.10
]

best_low_fpr = low_fpr.sort_values(
    ["Recall", "F1", "False_Positive_Rate"],
    ascending=[False, False, True]
).iloc[0]

print("\nBEST RECALL WITH FALSE POSITIVE RATE <= 10%")

print(best_low_fpr[display_columns])


# =====================================
# 7. SAVE COMPARISON RESULTS
# =====================================

comparison.to_csv(
    "results/all_validation_experiments.csv",
    index=False
)

best_per_algorithm.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

selection = pd.DataFrame([
    best_f1.to_dict(),
    best_low_fpr.to_dict()
])

selection["Selection"] = [
    "Highest_F1",
    "Highest_Recall_FPR_10"
]

selection.to_csv(
    "results/validation_model_selection.csv",
    index=False
)


# =====================================
# 8. VISUALIZE MODEL TRADE-OFFS
# =====================================

plt.figure(figsize=(12, 6))

for algorithm, group in comparison.groupby(
    "Algorithm"
):

    plt.scatter(
        group["False_Positive_Rate"] * 100,
        group["Recall"] * 100,
        label=algorithm,
        alpha=0.6
    )

plt.axvline(
    10,
    color="red",
    linestyle="--",
    label="Exploratory 10% FPR limit"
)

# Highlight highest F1 configuration
plt.scatter(
    best_f1["False_Positive_Rate"] * 100,
    best_f1["Recall"] * 100,
    marker="*",
    s=220,
    color="black",
    label="Highest F1"
)

plt.xlabel("False Positive Rate (%)")
plt.ylabel("Fault Recall (%)")
plt.title("Industrial Robot Fault Detection - Model Trade-offs")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/model_tradeoff_comparison.png",
    dpi=150
)

plt.show()