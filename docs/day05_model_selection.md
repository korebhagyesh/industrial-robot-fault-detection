# Day 5 - Supervised Learning and Model Selection

## Models Evaluated

- Majority-class baseline
- Z-score anomaly detection
- Isolation Forest
- Logistic Regression
- Random Forest

## Selected Model

Random Forest with 58 engineered sensor features.

## Frozen Operating Points

Primary threshold: 0.50

- Validation precision: 50%
- Validation recall: 27.5%
- Validation F1-score: 35.48%
- Validation false positive rate: 2.27%

Alternative threshold: 0.40

- Validation precision: 28.30%
- Validation recall: 37.5%
- Validation F1-score: 32.26%
- Validation false positive rate: 7.84%

## Independent Evaluation Plan

Reproduce the selected Random Forest using the original
training dataset and fixed model parameters.

Evaluate both predefined thresholds using the untouched
second recording block.

Do not tune the model or thresholds using test results.

## Limitation

Validation performance is insufficient for safety-critical
industrial deployment.