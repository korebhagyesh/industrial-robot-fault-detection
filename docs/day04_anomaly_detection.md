# Day 4 - Statistical and Unsupervised Fault Detection

## Majority-Class Baseline

- Accuracy: 92.38%
- Fault recall: 0%
- F1-score: 0%

## Z-Score Fault Detection

- Selected validation threshold: 1.5
- Fault recall: 100%
- F1-score: 14.41%
- False alarms: 475

## False Alarm Investigation

Joint 0 and Joint 1 temperatures were the dominant
Z-score sensors in 272 of 475 false alarms.

Normal temperature distributions shifted between
training and validation observations.

## Isolation Forest Experiments

| Experiment | F1-score | Recall | False Alarms |
|---|---:|---:|---:|
| Raw 19 features | 17.49% | 80% | 294 |
| Engineered 58 features | 18.03% | 82.5% | 293 |
| Without temperature | 18.56% | 77.5% | 263 |

## Engineering Findings

Feature engineering produced a small improvement
in validation performance.

Removing temperature features reduced false alarms
but also reduced fault recall.

The investigated anomaly detection methods remain
insufficient for practical deployment.

Supervised fault classification will be investigated next.

## Validation Note

All reported model results are validation results.
The final test dataset has not been used for model selection.