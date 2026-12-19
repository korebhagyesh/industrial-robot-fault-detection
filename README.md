# Industrial Robot Fault Detection

A research-based machine learning project for multi-sensor fault detection and condition monitoring of a Universal Robots UR3 collaborative robot using real industrial operational data.

## Project Overview

This project investigates the effectiveness of statistical, unsupervised and supervised machine learning methods for identifying abnormal operating conditions in industrial robots.

The project includes:

- Exploratory data analysis
- Sensor data visualization
- Data cleaning and timestamp validation
- Time-series feature engineering
- Chronological dataset splitting
- Machine learning model development
- Independent test evaluation
- Model interpretation
- Automated pipeline testing
- Interactive Streamlit dashboard

## Monitoring Dashboard

![Dashboard Overview](docs/dashboard_overview.png)

The dashboard provides interactive inspection of recorded robot sensor measurements, fault detection results, decision thresholds and feature importance.

It is a research prototype using recorded data, not a live robot monitoring or safety system.

## Dataset

**UR3 CobotOps — UCI Machine Learning Repository**

- Dataset: https://archive.ics.uci.edu/dataset/963/ur3%2Bcobotops
- Dataset DOI: https://doi.org/10.24432/C5J891
- Dataset license: CC BY 4.0

| Parameter | Value |
|---|---:|
| Original observations | 7,409 |
| Original columns | 24 |
| Raw sensor features | 19 |
| Complete observations | 7,355 |
| Normal observations after cleaning | 6,837 |
| Fault observations after cleaning | 518 |
| Engineered features | 58 |
| Observations after feature engineering | 6,083 |
| Median measurement interval | 1.005 seconds |

### Sensor Measurements

- Motor currents — joints J0–J5
- Joint temperatures — joints J0–J5
- Joint speeds — joints J0–J5
- Tool current

### Fault Types

- Robot protective stop
- Grip loss

## System Architecture

```mermaid
flowchart TD
    A[Raw UR3 Sensor Data] --> B[Data Cleaning]
    B --> C[Timestamp Validation]
    C --> D[Feature Engineering]
    D --> E[Chronological Data Splitting]
    E --> F[Model Training]
    F --> G[Validation and Model Selection]
    G --> H[Independent Test Evaluation]
    H --> I[Streamlit Dashboard]
    H --> J[Model Interpretation]
```

## Data Preprocessing and Feature Engineering

The preprocessing pipeline includes:

- Column name standardization
- ISO8601 timestamp conversion
- Timestamp validation
- Missing-value handling
- Recording block identification
- Continuous operation segmentation
- Binary fault label generation

The feature engineering pipeline generates:

| Feature Category | Features |
|---|---:|
| Original sensor measurements | 19 |
| Magnitude features | 13 |
| Rolling statistical features | 26 |
| **Total** | **58** |

Rolling statistics are calculated using trailing five-observation windows within continuous operation segments.

## Experimental Design

Chronological dataset splitting was used instead of random splitting to reduce temporal data leakage.

| Dataset | Observations | Fault Observations |
|---|---:|---:|
| Training | 1,826 | 145 |
| Validation | 525 | 40 |
| Independent test | 3,732 | 259 |
| **Total** | **6,083** | **444** |

The independent test recording was excluded from model selection and threshold optimization.

## Machine Learning Models

Five approaches were investigated:

1. Majority-class baseline
2. Statistical Z-score detection
3. Isolation Forest
4. Logistic Regression
5. Random Forest

Three feature configurations were investigated for the machine learning models:

- Raw sensor features — 19
- Engineered features — 58
- Engineered features without temperature — 52

## Validation Results

| Model | Precision | Recall | F1-Score | False Positive Rate |
|---|---:|---:|---:|---:|
| Majority baseline | 0.00% | 0.00% | 0.00% | 0.00% |
| Z-score | 7.77% | 100.00% | 14.41% | 97.94% |
| Isolation Forest | 10.54% | 77.50% | 18.56% | 54.23% |
| Logistic Regression | 26.32% | 25.00% | 25.64% | 5.77% |
| **Random Forest** | **50.00%** | **27.50%** | **35.48%** | **2.27%** |

Random Forest with 58 engineered features achieved the highest validation F1-score.

![Model Trade-offs](results/model_tradeoff_comparison.png)

## Independent Test Evaluation

Two operating thresholds were selected using the validation dataset before independent testing.

| Metric | Primary | Higher Recall |
|---|---:|---:|
| Decision threshold | 0.50 | 0.40 |
| Accuracy | 92.44% | 89.50% |
| Precision | 38.38% | 28.48% |
| Recall | 14.67% | 33.98% |
| F1-score | 21.23% | 30.99% |
| False positive rate | 1.76% | 6.36% |
| Detected fault observations | 38 | 88 |
| Missed fault observations | 221 | 171 |

![Independent Test Results](results/final_test_confusion_matrices.png)

Lowering the decision threshold increased fault recall but also increased false alarms.

The majority-class test accuracy was 93.06%, demonstrating why accuracy alone is insufficient for evaluating imbalanced fault detection datasets.

## Engineering Findings

- Industrial robot sensor measurements exhibit time-dependent operating behaviour.
- Temperature distribution shifts contributed substantially to false alarms in statistical anomaly detection.
- Rolling statistical features improved validation F1-score for Random Forest.
- Joint 3 motor current was among the most important learned model features.
- Fault detection performance varied between grip loss and protective stop observations.
- Independent test results demonstrated limited generalization between recording sessions.

Feature importance describes learned model behaviour and does not establish the physical root cause of a fault.

## Automated Testing

Seven automated pipeline tests were implemented using Pytest:

- Raw dataset structure
- Clean dataset validation
- Engineered feature validation
- Chronological data separation
- Rolling feature validation
- Model prediction consistency
- Saved evaluation consistency

All seven tests passed during local testing.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib
- Pytest
- Git and GitHub
- Visual Studio Code

## Project Structure

```text
industrial-robot-fault-detection/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── results/
├── src/
│   ├── inspect_data.py
│   ├── visualize_sensors.py
│   ├── preprocess_data.py
│   ├── feature_engineering.py
│   ├── inspect_splits.py
│   ├── split_data.py
│   ├── baseline_model.py
│   ├── zscore_model.py
│   ├── isolation_forest_model.py
│   ├── logistic_regression_model.py
│   ├── random_forest_model.py
│   ├── compare_models.py
│   ├── final_evaluation.py
│   └── analyze_final_model.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Reproduction

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the UR3 CobotOps dataset from the UCI Machine Learning Repository.

Place the original Excel file at:

```text
data/raw/dataset_02052023.xlsx
```

### 4. Reproduce preprocessing

```powershell
python src/preprocess_data.py
python src/feature_engineering.py
python src/split_data.py
```

### 5. Reproduce model experiments

```powershell
python src/baseline_model.py
python src/zscore_model.py
python src/isolation_forest_model.py
python src/logistic_regression_model.py
python src/random_forest_model.py
python src/compare_models.py
```

### 6. Run independent evaluation

```powershell
python src/final_evaluation.py
python src/analyze_final_model.py
```

Close any generated plot windows before proceeding to the next command.

### 7. Run automated tests

```powershell
python -m pytest tests/ -v
```

### 8. Launch the dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Raw data, generated datasets, trained model binaries and virtual environment files are excluded from version control and can be recreated locally.

## Limitations and Future Work

- Severe class imbalance
- Limited independent recording sessions
- Temperature-related distribution shifts
- Limited fault recall on unseen data
- Exclusion of incomplete rolling windows
- No real-time robot integration
- No demonstrated prediction of faults before their occurrence

Future development could investigate:

- Additional industrial robot datasets
- Operating-state-aware fault detection
- Improved temporal features
- Fault-specific classification models
- Sequence-based machine learning
- Validation with additional independent recording sessions

The current prototype is insufficient for practical industrial safety deployment.

## Research Reference

Tyrovolas et al. (2024). Leveraging Information Flow-Based Fuzzy Cognitive Maps for Interpretable Fault Diagnosis in Industrial Robotics.

https://doi.org/10.1007/978-3-031-63851-0_6

## Author

**Bhagyesh Sanjay Kore**

Master of Engineering — Mechatronics and Robotics  
Hochschule Schmalkalden, Germany

Research-based engineering portfolio project.