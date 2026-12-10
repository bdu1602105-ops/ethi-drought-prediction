"""
Barley Fertilizer Response Predictor  (Streamlit app)

Files needed in the same GitHub folder:
    app.py
    requirements.txt
    best_model_xgboost.joblib   <- the file saved by cell 20 of your notebook
                                   (any file named best_model_*.joblib works)
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Barley Fertilizer Response Predictor",
                   page_icon="🌾", layout="wide")

# ----------------------------------------------------------------------------
# Lookup tables taken from the training data (barley trial dataset)
# ----------------------------------------------------------------------------
# Location -> (Agro-ecological zone, Soil type)
LOCATION_INFO = {
    "Asasa":           ("SM4", "Vertisols"),
    "Bolososorie":     ("SH3", "Cambisols"),
    "Degem":           ("SH3", "Cambisols"),
    "Gololcha":        ("SH3", "Cambisols"),
    "Goshebado":       ("SM3", "Cambisols"),
    "Gudoberet":       ("SM4", "Cambisols"),
    "Guduru":          ("SH3", "Vertisols"),
    "Hagere Mariam":   ("SM4", "Cambisols"),
    "Kersa":           ("SH3", "Cambisols"),
    "Nejo":            ("SM3", "Vertisols"),
    "Samera":          ("SM4", "Cambisols"),
    "Sinanana Dinsho": ("SH3", "Cambisols"),
    "Woreilu":         ("SH3", "Cambisols"),
}

# Rates (kg/ha) used in the trials for every nutrient (0 = control, not predicted)
RATES = {
    "N": [46, 92, 138, 184, 230],
    "P": [23, 46, 69, 92, 115],
    "K": [18, 36, 54, 72, 90],
    "S": [10, 20, 30, 40, 50],
}
MAX_RATE = {k: max(v) for k, v in RATES.items()}

# Typical baseline (unfertilised) grain yield in kg/ha for each Location + Nutrient
# trial. A nutrient missing for a location means it was not tested there.
TYPICAL_CONTROL_GY = {
    "Asasa":           {"N": 2965, "P": 2137, "S": 2902},
    "Bolososorie":     {"N": 802,  "P": 463,  "K": 458, "S": 778},
    "Degem":           {"P": 3124, "K": 2430},
    "Gololcha":        {"N": 2129, "P": 1581, "K": 1460, "S": 2326},
    "Goshebado":       {"N": 1516, "P": 1941, "K": 4511, "S": 3950},
    "Gudoberet":       {"N": 2266, "P": 3208, "K": 3861, "S": 4417},
    "Guduru":          {"N": 2057, "P": 2601, "K": 2022, "S": 2649},
    "Hagere Mariam":   {"N": 2351, "P": 3407, "K": 3636, "S": 3828},
    "Kersa":           {"N": 1136, "P": 1657, "K": 1566, "S": 1134},
    "Nejo":            {"N": 2797, "P": 2622, "K": 2667, "S": 2168},
    "Samera":          {"N": 2333, "P": 3917, "K": 3565, "S": 4250},
    "Sinanana Dinsho": {"N": 3816, "P": 3324, "K": 3172, "S": 3046},
    "Woreilu":         {"N": 3599, "P": 2883, "K": 2782, "S": 2262},
}

NUTRIENT_NAMES = {"N": "Nitrogen (N)", "P": "Phosphorus (P)",
                  "K": "Potassium (K)", "S": "Sulphur (S)"}

# Must be the same columns, in the same order, as used for training
CAT_FEATURES = ["Nutrient", "Location", "Agro_Ecological_Zone", "SOIL_TYPE", "Loc_Nut"]
NUM_FEATURES = ["Rate", "Rate_frac", "Control_GY"]
FEATURES = CAT_FEATURES + NUM_FEATURES

# Test-set scores from your notebook, written as decimals (0.71 means 71%).
# Leave a score as None if you do not have it: the app will show "Not added".
TEST_METRICS = {
    "Accuracy": None,
    "Precision": None,
    "Recall": None,
    "F1-score": None,
    "ROC-AUC": None,
}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model ...")
def load_model():
    """Load the first best_model_*.joblib found next to this file."""
    folder = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(folder, "best_model_*.joblib")))
    if not files:
        return None, None
    return joblib.load(files[0]), os.path.basename(files[0])


def make_rows(location, nutrient, rates, control_gy):
    """Build the input table exactly like the training features."""
    zone, soil = LOCATION_INFO[location]
    return pd.DataFrame({
        "Nutrient": nutrient,
        "Location": location,
        "Agro_Ecological_Zone": zone,
        "SOIL_TYPE": soil,
        "Loc_Nut": f"{location}_{nutrient}",
        "Rate": rates,
        "Rate_frac": [r / MAX_RATE[nutrient] for r in rates],
        "Control_GY": float(control_gy),
    })[FEATURES]


# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
model, model_file = load_model()

st.title("🌾 Barley Fertilizer Response Predictor")
st.caption("Predicts whether a fertilizer treatment will be **Responsive** "
           "(grain yield at least 10% above the unfertilised control) "
           "or **Non-responsive**.")

if model is None:
    st.error("Model file not found. Upload `best_model_*.joblib` (saved by cell 20 "
             "of your notebook) to the same folder as `app.py`.")
    st.stop()

# ----------------------------------------------------------------------------
# Sidebar inputs
# ----------------------------------------------------------------------------
st.sidebar.header("Field and treatment")

location = st.sidebar.selectbox("Location", sorted(LOCATION_INFO))
zone, soil = LOCATION_INFO[location]
st.sidebar.write(f"**Agro-ecological zone:** {zone}")
st.sidebar.write(f"**Soil type:** {soil}")

tested = list(TYPICAL_CONTROL_GY[location])
nutrient = st.sidebar.selectbox("Nutrient", tested,
                                format_func=lambda n: NUTRIENT_NAMES[n])

rate = st.sidebar.select_slider("Fertilizer rate (kg/ha)", options=RATES[nutrient],
                                value=RATES[nutrient][len(RATES[nutrient]) // 2])

default_ctrl = int(TYPICAL_CONTROL_GY[location][nutrient])
control_gy = st.sidebar.number_input(
    "Baseline yield without fertilizer (kg/ha)",
    min_value=100, max_value=8000, value=default_ctrl, step=50,
    help="Expected grain yield of the field if NO fertilizer is applied. "
         "The default is the average from the trial at this location.")

cutoff = st.sidebar.slider("Probability needed to call it 'Responsive'",
                           0.30, 0.80, 0.50, 0.05)

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
tab_over, tab_pred, tab_rec, tab_scan, tab_perf, tab_about = st.tabs(
    ["Overview", "Prediction", "Recommendation", "Best rate",
     "Model performance", "About the model"])

with tab_over:
    st.subheader("Overview")
    st.write("This dashboard estimates whether applying a fertilizer to barley "
             "will raise grain yield by at least 10%. Choose the field and "
             "treatment in the sidebar.")
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Locations", len(LOCATION_INFO))
    o2.metric("Nutrients", len(NUTRIENT_NAMES))
    o3.metric("Model inputs", len(FEATURES))
    o4.metric("Model", "Random Forest")
    st.markdown("**Trial locations**")
    st.dataframe(pd.DataFrame([
        {"Location": loc, "Agro-ecological zone": z, "Soil type": so,
         "Nutrients tested": ", ".join(TYPICAL_CONTROL_GY[loc])}
        for loc, (z, so) in LOCATION_INFO.items()
    ]), hide_index=True)

with tab_pred:
    row = make_rows(location, nutrient, [rate], control_gy)
    prob = float(model.predict_proba(row)[0, 1])
    label = "Responsive" if prob >= cutoff else "Non-responsive"

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", label)
    c2.metric("Probability of response", f"{prob:.0%}")
    c3.metric("Treatment", f"{nutrient} at {rate} kg/ha")
    st.progress(min(max(prob, 0.0), 1.0))

    if label == "Responsive":
        st.success(f"At **{location}**, applying **{NUTRIENT_NAMES[nutrient]}** at "
                   f"**{rate} kg/ha** is likely to raise grain yield by 10% or more.")
    else:
        st.warning(f"At **{location}**, applying **{NUTRIENT_NAMES[nutrient]}** at "
                   f"**{rate} kg/ha** is unlikely to give a clear (10%+) yield gain.")

    with st.expander("Input values sent to the model"):
        st.dataframe(row, hide_index=True)

with tab_rec:
    st.subheader(f"Recommendation for {NUTRIENT_NAMES[nutrient]} at {location}")
    rec_prob = model.predict_proba(
        make_rows(location, nutrient, RATES[nutrient], control_gy))[:, 1]
    passing = [(r, p) for r, p in zip(RATES[nutrient], rec_prob) if p >= cutoff]

    if passing:
        best_rate, best_prob = passing[0]
        st.success(f"Consider **{best_rate} kg/ha**. It is the lowest tested rate "
                   f"predicted to be responsive (probability {best_prob:.0%}).")
    else:
        st.warning(f"Applying {NUTRIENT_NAMES[nutrient]} is not recommended by this "
                   "model: no tested rate reaches the probability cut-off.")

    if nutrient in ("K", "S"):
        st.info("Low confidence: predictions for K and S are weak.")
    if cutoff < 0.5:
        st.info("The cut-off is below 0.50, so false 'Responsive' results are "
                "more likely.")
    st.markdown("""
**Before applying fertilizer**
- Confirm with a soil test or a local agronomist.
- Compare the fertilizer cost with the value of the expected extra grain.
""")

with tab_scan:
    st.subheader(f"Response probability for every {nutrient} rate at {location}")
    scan = make_rows(location, nutrient, RATES[nutrient], control_gy)
    scan_prob = model.predict_proba(scan)[:, 1]
    scan_df = pd.DataFrame({
        "Rate (kg/ha)": RATES[nutrient],
        "Probability of response": np.round(scan_prob, 3),
        "Prediction": np.where(scan_prob >= cutoff, "Responsive", "Non-responsive"),
    })

    st.line_chart(scan_df.set_index("Rate (kg/ha)")["Probability of response"])
    st.dataframe(scan_df, hide_index=True)

    ok = scan_df[scan_df["Probability of response"] >= cutoff]
    if len(ok):
        best = int(ok.iloc[0]["Rate (kg/ha)"])
        st.success(f"Lowest rate predicted as responsive: **{best} kg/ha** of "
                   f"{NUTRIENT_NAMES[nutrient]}.")
    else:
        st.info("No tested rate reaches the probability cut-off, so a clear yield "
                f"gain from {NUTRIENT_NAMES[nutrient]} is unlikely here.")

with tab_perf:
    st.subheader("Model performance")
    st.write("Accuracy in testing was about **70-73%**.")
    for col, (name, value) in zip(st.columns(len(TEST_METRICS)), TEST_METRICS.items()):
        col.metric(name, "Not added" if value is None else f"{value:.1%}")

    st.markdown("**Which inputs the model relies on most**")
    names = model.named_steps["prep"].get_feature_names_out()
    scores = model.named_steps["model"].feature_importances_
    totals = {f: 0.0 for f in FEATURES}
    for name, score in zip(names, scores):
        kind, column = name.split("__", 1)
        if kind == "num":
            totals[column] += score
        else:
            # one-hot columns look like Location_Degem: add them to "Location"
            totals[next(f for f in CAT_FEATURES if column.startswith(f + "_"))] += score
    st.bar_chart(pd.Series(totals, name="Importance"), horizontal=True)
    st.caption("Importance shows how much the model uses an input. It is not "
               "accuracy, and it does not prove cause and effect.")

with tab_about:
    st.markdown(f"""
**Model file:** `{model_file}`

**How it works.** The model was trained on a barley fertilizer trial (4 nutrients,
6 rates each, 13 locations). It uses the nutrient, rate, relative rate, location,
agro-ecological zone, soil type, location x nutrient interaction and the baseline
yield of the unfertilised plot.

**Important limits**
- Accuracy in testing was about **70-73%**, not close to 100%. Plots with the same
  treatment varied a lot in the trial, and the data has no weather, rainfall or soil
  chemistry information.
- Nitrogen (N) shows the clearest response. Predictions for **K and S are weak**
  because those nutrients rarely changed yield in the trial.
- Predictions are only meaningful for the 13 trial locations and the rates listed.
- Use the result as decision support together with local agronomist advice,
  not as a replacement for it.
""")
