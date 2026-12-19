import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="UR3 Robot Condition Monitoring",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "random_forest.joblib"
)

DATA_PATH = (
    ROOT / "data" / "processed" / "test.csv"
)

st.title("UR3 Robot Condition Monitoring")

st.caption(
    "Industrial sensor analysis and machine learning "
    "fault detection research prototype"
)

st.warning(
    "Recorded test data only. This dashboard is not "
    "a live robot monitoring or safety system."
)

if not MODEL_PATH.exists() or not DATA_PATH.exists():

    st.error(
        "Model or processed test dataset is missing. "
        "Run the data pipeline and final evaluation first."
    )

    st.stop()


# =====================================
# 2. LOAD MODEL AND RECORDED DATA
# =====================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_recorded_data():

    df = pd.read_csv(DATA_PATH)

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        format="ISO8601",
        utc=True
    )

    bundle = load_model()

    model = bundle["model"]

    features = bundle["features"]

    df["Fault_Score"] = model.predict_proba(
        df[features]
    )[:, 1]

    return df.sort_values("Timestamp")


bundle = load_model()

model = bundle["model"]

df = load_recorded_data().copy()


# =====================================
# 3. SIDEBAR CONTROLS
# =====================================

st.sidebar.header("Monitoring Controls")

operating_point = st.sidebar.radio(
    "Frozen operating point",
    ["Primary_F1", "Alternative_Recall"],
    format_func=lambda value: {
        "Primary_F1": "Primary — 0.50",
        "Alternative_Recall": "Higher recall — 0.40"
    }[value]
)

threshold = bundle["thresholds"][operating_point]

df["Predicted_Fault"] = (
    df["Fault_Score"] >= threshold
).astype(int)

st.sidebar.metric(
    "Detection threshold",
    f"{threshold:.2f}"
)


# =====================================
# 4. DASHBOARD NAVIGATION
# =====================================

overview_tab, sensor_tab, model_tab = st.tabs([
    "Test Evaluation",
    "Sensor Inspection",
    "Model Interpretation"
])


# =====================================
# 5. TEST EVALUATION
# =====================================

with overview_tab:

    st.header("Independent Test Recording")

    tn, fp, fn, tp = confusion_matrix(
        df["Fault"],
        df["Predicted_Fault"],
        labels=[0, 1]
    ).ravel()

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    fpr = fp / (fp + tn)

    st.caption(
        f"{len(df):,} recorded observations | "
        f"{int(df['Fault'].sum())} fault observations"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Fault recall", f"{recall:.1%}")

    col2.metric("Precision", f"{precision:.1%}")

    col3.metric("False positive rate", f"{fpr:.1%}")

    col4.metric("Missed fault observations", int(fn))

    left, right = st.columns(2)

    with left:

        st.subheader("Confusion Matrix")

        fig, ax = plt.subplots(figsize=(6, 5))

        display = ConfusionMatrixDisplay(
            confusion_matrix=np.array([
                [tn, fp],
                [fn, tp]
            ]),
            display_labels=["Normal", "Fault"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        st.pyplot(fig)

        plt.close(fig)

    with right:

        st.subheader("Fault-Type Analysis")

        protective_stop = (
            df["Robot_ProtectiveStop"] == 1
        )

        grip_loss = (
            df["grip_lost"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        df["Fault_Type"] = np.select(
            [
                protective_stop & grip_loss,
                protective_stop,
                grip_loss
            ],
            [
                "Both Faults",
                "Protective Stop",
                "Grip Loss"
            ],
            default="Normal"
        )

        summary = df.groupby(
            "Fault_Type"
        ).agg(
            Observations=("Fault", "size"),
            Flagged=("Predicted_Fault", "sum")
        ).reset_index()

        summary["Flag_Rate_%"] = (
            summary["Flagged"]
            / summary["Observations"]
            * 100
        ).round(2)

        st.dataframe(
            summary,
            hide_index=True
        )


# =====================================
# 6. INDIVIDUAL SENSOR INSPECTION
# =====================================

with sensor_tab:

    st.header("Robot Joint Sensor Inspection")

    c1, c2 = st.columns(2)

    selected_cycle = c1.selectbox(
        "Operation cycle",
        sorted(df["cycle"].unique())
    )

    selected_joint = c2.selectbox(
        "Robot joint",
        list(range(6))
    )

    cycle_data = df[
        df["cycle"] == selected_cycle
    ].copy()

    cycle_data["Elapsed_Seconds"] = (
        cycle_data["Timestamp"]
        - cycle_data["Timestamp"].iloc[0]
    ).dt.total_seconds()

    current_col = f"Current_J{selected_joint}"

    temperature_col = (
        f"Temperature_J{selected_joint}"
    )

    speed_col = f"Speed_J{selected_joint}"

    time = cycle_data["Elapsed_Seconds"]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(11, 9),
        sharex=True
    )

    axes[0].scatter(
        time, cycle_data[current_col],
        s=15, color="steelblue"
    )

    axes[0].set_ylabel("Current (A)")

    axes[1].scatter(
        time, cycle_data[temperature_col],
        s=15, color="darkorange"
    )

    axes[1].set_ylabel("Temp. (°C)")

    axes[2].scatter(
        time, cycle_data[speed_col],
        s=15, color="seagreen"
    )

    axes[2].set_ylabel("Speed (°/s)")

    axes[3].scatter(
        time, cycle_data["Fault_Score"],
        s=15, color="steelblue",
        label="Model score"
    )

    actual_faults = cycle_data[
        cycle_data["Fault"] == 1
    ]

    axes[3].scatter(
        actual_faults["Elapsed_Seconds"],
        actual_faults["Fault_Score"],
        color="tomato",
        s=35,
        label="Recorded fault"
    )

    axes[3].axhline(
        threshold,
        color="red",
        linestyle="--",
        label="Frozen threshold"
    )

    axes[3].set_ylabel("Fault score")

    axes[3].set_xlabel("Elapsed time (seconds)")

    axes[3].set_ylim(0, 1)

    axes[3].legend()

    for ax in axes:

        ax.grid(True, alpha=0.3)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Recorded Observations")

    display_data = cycle_data[[
        "Timestamp",
        current_col,
        temperature_col,
        speed_col,
        "Fault",
        "Fault_Score",
        "Predicted_Fault"
    ]].copy()

    display_data["Fault_Score"] = (
        display_data["Fault_Score"].round(3)
    )

    st.dataframe(
        display_data,
        hide_index=True
    )


# =====================================
# 7. MODEL INTERPRETATION
# =====================================

with model_tab:

    st.header("Random Forest Feature Importance")

    importance = pd.Series(
        model.feature_importances_,
        index=bundle["features"]
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    importance.head(12).sort_values().plot.barh(
        ax=ax,
        color="steelblue"
    )

    ax.set_xlabel(
        "Impurity-based feature importance"
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Feature importance describes learned model "
        "behaviour, not the physical cause of faults."
    )