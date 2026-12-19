import pandas as pd
import numpy as np
import pytest
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix


# =====================================
# SHARED TEST RESOURCES
# =====================================

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def datasets():

    folder = ROOT / "data" / "processed"

    return {
        "clean": pd.read_csv(
            folder / "ur3_clean.csv"
        ),
        "features": pd.read_csv(
            folder / "ur3_features.csv"
        ),
        "train": pd.read_csv(
            folder / "train.csv"
        ),
        "validation": pd.read_csv(
            folder / "validation.csv"
        ),
        "test": pd.read_csv(
            folder / "test.csv"
        )
    }


@pytest.fixture(scope="module")
def model_bundle():

    return joblib.load(
        ROOT / "models" / "random_forest.joblib"
    )


# =====================================
# TEST 1 - RAW DATASET INTEGRITY
# =====================================

def test_raw_dataset_shape():

    raw = pd.read_excel(
        ROOT / "data" / "raw"
        / "dataset_02052023.xlsx"
    )

    assert raw.shape == (7409, 24)


# =====================================
# TEST 2 - CLEAN DATA AND FAULT LABELS
# =====================================

def test_clean_data(datasets):

    clean = datasets["clean"]

    assert len(clean) == 7355

    assert clean.isnull().sum().sum() == 0

    timestamps = pd.to_datetime(
        clean["Timestamp"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )

    assert timestamps.notna().all()

    grip_loss = (
        clean["grip_lost"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    expected_fault = (
        (clean["Robot_ProtectiveStop"] == 1)
        | grip_loss
    ).astype(int)

    np.testing.assert_array_equal(
        clean["Fault"],
        expected_fault
    )


# =====================================
# TEST 3 - FEATURE VALIDATION
# =====================================

def test_engineered_features(
    datasets,
    model_bundle
):

    data = datasets["features"]

    features = model_bundle["features"]

    forbidden_columns = {
        "Fault",
        "Robot_ProtectiveStop",
        "grip_lost",
        "Timestamp",
        "Num",
        "cycle",
        "Recording_Block",
        "Segment_ID"
    }

    assert len(features) == 58

    assert len(set(features)) == 58

    assert forbidden_columns.isdisjoint(features)

    assert len(data) == 6083

    assert data[features].isnull().sum().sum() == 0

    assert np.isfinite(
        data[features].to_numpy()
    ).all()


# =====================================
# TEST 4 - DATA SPLIT VALIDATION
# =====================================

def test_data_splits(datasets):

    train = datasets["train"]

    validation = datasets["validation"]

    test = datasets["test"]

    splits = [train, validation, test]

    groups = [
        set(zip(
            df["Recording_Block"],
            df["cycle"]
        ))
        for df in splits
    ]

    assert groups[0].isdisjoint(groups[1])

    assert groups[0].isdisjoint(groups[2])

    assert groups[1].isdisjoint(groups[2])

    assert sum(
        len(df) for df in splits
    ) == len(datasets["features"])

    timestamps = [
        pd.to_datetime(
            df["Timestamp"],
            format="ISO8601",
            utc=True
        )
        for df in splits
    ]

    assert (
        timestamps[0].max()
        < timestamps[1].min()
    )

    assert (
        timestamps[1].max()
        < timestamps[2].min()
    )

    for df in splits:

        assert set(df["Fault"].unique()) == {0, 1}


# =====================================
# TEST 5 - ROLLING FEATURE VALIDATION
# =====================================

def test_rolling_features(datasets):

    clean = datasets["clean"].copy()

    engineered = datasets["features"]

    clean["Timestamp"] = pd.to_datetime(
        clean["Timestamp"],
        format="ISO8601",
        utc=True
    )

    clean = clean.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    sample_positions = [
        0,
        len(engineered) // 2,
        len(engineered) - 1
    ]

    for position in sample_positions:

        row = engineered.iloc[position]

        matches = clean.index[
            clean["Num"] == row["Num"]
        ]

        assert len(matches) == 1

        index = matches[0]

        assert index >= 4

        window = clean.iloc[
            index - 4:index + 1
        ]

        assert len(window) == 5

        assert window["cycle"].nunique() == 1

        assert (
            window["Recording_Block"].nunique()
            == 1
        )

        assert (
            window["Num"].diff().dropna() == 1
        ).all()

        assert (
            window["Timestamp"]
            .diff()
            .dt.total_seconds()
            .dropna() <= 1.5
        ).all()

        values = window["Current_J3"].abs()

        assert (
            row["Current_J3_abs_rolling_mean"]
            == pytest.approx(values.mean())
        )

        assert (
            row["Current_J3_abs_rolling_std"]
            == pytest.approx(values.std(ddof=0))
        )


# =====================================
# TEST 6 - MODEL FUNCTIONALITY
# =====================================

def test_model_predictions(
    datasets,
    model_bundle
):

    model = model_bundle["model"]

    features = model_bundle["features"]

    sample = datasets["validation"][
        features
    ].head(10)

    probabilities = model.predict_proba(sample)

    assert probabilities.shape == (10, 2)

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(10)
    )


# =====================================
# TEST 7 - RESULT REPRODUCIBILITY
# =====================================

def test_saved_evaluation(
    datasets,
    model_bundle
):

    model = model_bundle["model"]

    features = model_bundle["features"]

    thresholds = model_bundle["thresholds"]

    test = datasets["test"]

    scores = model.predict_proba(
        test[features]
    )[:, 1]

    saved_results = pd.read_csv(
        ROOT / "results"
        / "final_test_metrics.csv"
    )

    for name, threshold in thresholds.items():

        predictions = (
            scores >= threshold
        ).astype(int)

        actual = confusion_matrix(
            test["Fault"],
            predictions,
            labels=[0, 1]
        ).ravel()

        expected = saved_results.loc[
            saved_results["Operating_Point"] == name,
            ["TN", "FP", "FN", "TP"]
        ].iloc[0].to_numpy()

        np.testing.assert_array_equal(
            actual,
            expected
        )