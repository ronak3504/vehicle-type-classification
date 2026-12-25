"""Streamlit app: streamlit run app.py"""

import os
from itertools import groupby
from pathlib import Path

import streamlit as st

from vehicle_type.config import CLASS_PROFILES, CLASSES, METADATA_FILE, MODEL_DIR, MODEL_FILE
from vehicle_type.features import SPECS
from vehicle_type.predict import (
    InvalidVehicleError,
    ModelLoadError,
    ModelNotFoundError,
    VehicleClassifier,
)

model_dir = Path(os.environ.get("VEHICLE_MODEL_DIR", MODEL_DIR))


@st.cache_resource(show_spinner="Loading model...")
def load_classifier(directory: str, version: tuple) -> VehicleClassifier:
    """`version` changes when the model is retrained, which refreshes the cache."""
    return VehicleClassifier.load(Path(directory))


def artifact_version() -> tuple:
    paths = (model_dir / MODEL_FILE, model_dir / METADATA_FILE)
    return tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)


st.set_page_config(page_title="Vehicle Type Classifier", page_icon="🚗")
st.title("Vehicle Type Classifier")
st.caption(
    "Predicts one of three vehicle classes from 20 specifications. The dataset appears to be "
    "synthetic, so do not rely on predictions for real vehicles."
)

try:
    classifier = load_classifier(str(model_dir), artifact_version())
except ModelNotFoundError:
    st.warning("No trained model found yet.")
    st.markdown(
        "Add the dataset as `data/vehicle_train_10000.csv`, train the model, then reload this page:"
    )
    st.code("python -m vehicle_type.train", language="bash")
    st.stop()
except ModelLoadError as exc:
    st.error(str(exc))
    st.stop()

presets = {"Typical vehicle": classifier.inputs["typical"]}
presets |= {f"Typical Class {c}": classifier.inputs["typical_by_class"][str(c)] for c in CLASSES}
preset = st.selectbox(
    "Start from", list(presets), help="Fills in median values, which you can then edit."
)

vehicle = {}
with st.form("vehicle"):
    for group, specs in groupby(SPECS, key=lambda s: s.group):
        st.subheader(group)
        columns = st.columns(3)
        for i, spec in enumerate(specs):
            number = float if spec.decimals else int
            low, high = classifier.inputs["ranges"][spec.name]
            step = number(10**-spec.decimals)
            vehicle[spec.name] = columns[i % 3].number_input(
                spec.label,
                min_value=step,
                value=number(round(presets[preset][spec.name], spec.decimals)),
                step=step,
                format=f"%.{spec.decimals}f" if spec.decimals else "%d",
                help=f"Training range: {low:g} to {high:g}",
                key=f"{preset}:{spec.name}",
            )
    submitted = st.form_submit_button("Classify vehicle", type="primary")

if submitted:
    try:
        result = classifier.predict(vehicle)
    except InvalidVehicleError as exc:
        st.error(str(exc))
    else:
        st.metric("Predicted class", f"Class {result.vehicle_class}")
        st.write(f"Our interpretation: {CLASS_PROFILES[result.vehicle_class]}.")
        for c, probability in result.probabilities.items():
            st.progress(probability, text=f"Class {c}: {probability:.1%}")
        for message in result.warnings:
            st.warning(message)

with st.expander("What do the classes mean?"):
    st.write(
        "The dataset does not name its classes. These descriptions are our interpretation of "
        "each class's average values, not official labels."
    )
    st.markdown("\n".join(f"- **Class {c}:** {text}" for c, text in CLASS_PROFILES.items()))

metrics = classifier.metadata["metrics"]
with st.expander("About the model"):
    st.write(
        f"Model: {metrics['model'].replace('_', ' ')}, trained on {metrics['rows']:,} vehicles. "
        f"Scores below come from {metrics['holdout_rows']:,} vehicles held out from tuning "
        "and model selection."
    )
    holdout = metrics["holdout"]
    for column, (label, key) in zip(
        st.columns(3),
        [("Accuracy", "accuracy"), ("Macro F1", "macro_f1"), ("ROC-AUC", "roc_auc_ovr")],
    ):
        column.metric(label, f"{holdout[key]:.3f}")
    st.caption(
        "The specifications are strongly related (longer vehicles are usually heavier, for "
        "example), so unrealistic combinations can give confident but meaningless predictions."
    )
