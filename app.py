# -*- coding: utf-8 -*-
"""
Drought Intelligence - Agricultural Drought Risk Prediction and Recommendation System (Ethiopia)

Pages: Overview | Data Explorer | Prediction Interface | Recommendations | Model Performance
Run locally:  streamlit run app.py
"""
import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "drought_model.pkl"
ARTIFACTS_PATH = BASE_DIR / "model" / "model_artifacts.json"
DATA_PATH = BASE_DIR / "data" / "data.xlsx"
SHEET_NAME = "Enhanced_Dataset"
BANNER_FILES = [BASE_DIR / "assets" / n for n in ("banner.jpg", "banner.jpeg", "banner.png")]

TARGET_COLUMN = "Drought_Risk_Category"
TARGET_ENCODED = "Drought_Risk"
RISK_ORDER = ["No Drought", "Moderate Drought", "Severe Drought"]
RISK_COLORS = {"No Drought": "#2e7d32", "Moderate Drought": "#f9a825", "Severe Drought": "#c62828"}
RISK_EMOJI = {"No Drought": "🟢", "Moderate Drought": "🟠", "Severe Drought": "🔴"}
BASE_NUMERIC = ["Rainfall_mm", "Max_Temp_C", "Min_Temp_C", "Humidity_pct",
                "Evapotranspiration_mm", "Soil_Moisture_pct"]
NICE = {
    "Rainfall_mm": "Rainfall (mm)", "Max_Temp_C": "Max temperature (°C)", "Min_Temp_C": "Min temperature (°C)",
    "Mean_Temp_C": "Mean temperature (°C)", "Temperature_Range_C": "Temperature range (°C)",
    "Humidity_pct": "Humidity (%)", "Evapotranspiration_mm": "Evapotranspiration (mm/day)",
    "Soil_Moisture_pct": "Soil moisture (%)", "Rainfall_Anomaly_pct": "Rainfall anomaly (%)",
    "SPI_3_Month": "SPI 3-month (proxy)", "Region": "Region", "Agro_Ecological_Zone": "Agro-ecological zone",
}

st.set_page_config(page_title="Drought Intelligence | Ethiopia", page_icon="🌾", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.3rem; max-width: 1280px;}
.hero {border-radius: 18px; margin-bottom: 1.3rem; background-size: cover; background-position: center;
       overflow: hidden; box-shadow: 0 8px 26px rgba(0,0,0,.20);}
.hero-overlay {padding: 28px 30px 22px 30px; background: linear-gradient(90deg, rgba(8,45,12,.62), rgba(0,0,0,.12));}
.hero h1 {color:#ffffff; margin:0 0 4px 0; font-size:2.1rem; line-height:1.2;}
.hero p {color:#f1f8e9; margin:0 0 16px 0; font-size:1.05rem;}
.tiles {display:flex; gap:12px; flex-wrap:wrap;}
.tile {flex:1 1 190px; background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.32);
       border-radius:14px; padding:12px 14px; color:#ffffff; transition:transform .2s, background .2s, box-shadow .2s; cursor:default;}
.tile:hover {transform:translateY(-6px); background:rgba(255,255,255,.30); box-shadow:0 8px 18px rgba(0,0,0,.25);}
.tile b {display:block; font-size:1rem; margin-bottom:2px;}
.tile span {font-size:.82rem; opacity:.92;}
.risk-card {border-radius:16px; padding:18px 22px; color:#ffffff; box-shadow:0 4px 16px rgba(0,0,0,.18);}
.risk-card h2 {color:#ffffff; margin:0; font-size:1.8rem;}
.risk-card p {margin:4px 0 0 0; opacity:.95;}
.chip {display:inline-block; background:#e8f5e9; color:#1b5e20; border:1px solid #a5d6a7; border-radius:999px;
       padding:4px 14px; margin:4px 6px 4px 0; font-weight:600; font-size:.92rem;}
.action-card {border-left:6px solid #2e7d32; background:#f6faf3; color:#1b2a1b; border-radius:10px; padding:14px 18px; margin:6px 0;}
.note-box {border-left:6px solid #f9a825; background:#fffbe6; color:#3b3000; border-radius:10px; padding:12px 16px; margin:10px 0;}
</style>
""",
    unsafe_allow_html=True,
)


def show_plot(fig):
    """Display a Plotly figure at full width."""
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                                   # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True)


def show_table(df, **kwargs):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


# ----------------------------------------------------------------------------
# Loading: artifacts, data, model
# ----------------------------------------------------------------------------
@st.cache_data
def load_artifacts():
    with open(ARTIFACTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def add_derived_features(frame, spi_ref):
    """Same feature engineering as the training notebook (cell 4)."""
    frame = frame.copy()
    frame["Mean_Temp_C"] = (frame["Max_Temp_C"] + frame["Min_Temp_C"]) / 2
    frame["Temperature_Range_C"] = frame["Max_Temp_C"] - frame["Min_Temp_C"]
    frame["Rainfall_Anomaly_pct"] = (frame["Rainfall_mm"] - spi_ref["rain_median"]) / spi_ref["rain_median"] * 100
    if "SPI_3_Month" not in frame.columns:
        frame["SPI_3_Month"] = (frame["Rainfall_mm"] - spi_ref["rain_mean"]) / spi_ref["rain_std"]
    return frame


@st.cache_data
def load_data(spi_ref):
    df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    for col in ["Region", "Location", "Agro_Ecological_Zone", TARGET_COLUMN]:
        df[col] = df[col].astype(str).str.strip()
    for col in BASE_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates().reset_index(drop=True)
    df["Rainfall_mm"] = df["Rainfall_mm"].where(df["Rainfall_mm"] >= 0)
    df["Humidity_pct"] = df["Humidity_pct"].clip(0, 100)
    df["Soil_Moisture_pct"] = df["Soil_Moisture_pct"].clip(0, 100)
    df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    df = add_derived_features(df, spi_ref)
    df[TARGET_ENCODED] = df[TARGET_COLUMN].map({n: i for i, n in enumerate(RISK_ORDER)})
    return df


def train_fallback_model(df, features, categorical, numeric):
    """Used only if the saved model cannot be loaded (for example a scikit-learn version mismatch)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    model = Pipeline([("preprocess", pre),
                      ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                       random_state=42, n_jobs=-1))])
    model.fit(df[features], df[TARGET_ENCODED])
    return model


@st.cache_resource
def load_model(_df, features, categorical, numeric):
    try:
        model = joblib.load(MODEL_PATH)
        model.predict(_df[features].head(3))            # smoke test
        return model, "saved model"
    except Exception:
        return train_fallback_model(_df, features, categorical, numeric), "fallback Random Forest (saved model could not be loaded)"


@st.cache_data
def banner_background():
    for path in BANNER_FILES:
        if path.exists():
            mime = "image/png" if path.suffix == ".png" else "image/jpeg"
            data = base64.b64encode(path.read_bytes()).decode()
            return f"background-image: linear-gradient(rgba(0,0,0,.28), rgba(0,0,0,.28)), url(data:{mime};base64,{data});"
    return "background-image: linear-gradient(110deg, #1b5e20 0%, #43a047 32%, #c5a572 66%, #8d6e63 100%);"


def hero(title, subtitle):
    tiles = [("🎯", "Smart Prediction", "ML-based drought risk"),
             ("📊", "Risk Analysis", "Explore rainfall and climate"),
             ("🌽", "Crop Recommendation", "Crops that fit the risk"),
             ("🚜", "Agricultural Actions", "Practical steps for farmers")]
    tiles_html = "".join(f'<div class="tile"><b>{icon} {name}</b><span>{desc}</span></div>' for icon, name, desc in tiles)
    html = (f'<div class="hero" style="{banner_background()}"><div class="hero-overlay">'
            f"<h1>{title}</h1><p>{subtitle}</p><div class=\"tiles\">{tiles_html}</div></div></div>")
    st.markdown(html, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Prediction helpers
# ----------------------------------------------------------------------------
def predict_proba(model, frame, spi_ref, features):
    frame = add_derived_features(frame, spi_ref)
    proba = model.predict_proba(frame[features])
    out = np.zeros((len(frame), 3))
    for col, cls in enumerate(model.classes_):
        out[:, int(cls)] = proba[:, col]
    return out


def lookup_crops(art, zone, risk):
    return art["crops_by_zone_risk"].get(f"{zone}|{risk}", art["crops_by_risk"][risk])


def feature_importance(model):
    pre, clf = model.named_steps["preprocess"], model.named_steps["model"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    imp = pd.Series(clf.feature_importances_, index=names)
    grouped = {}
    for name, value in imp.items():
        base = next((c for c in ("Agro_Ecological_Zone", "Region") if name.startswith(c + "_")), name)
        grouped[base] = grouped.get(base, 0) + float(value)
    return pd.Series(grouped).sort_values(ascending=False)


# ----------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------
if not (ARTIFACTS_PATH.exists() and DATA_PATH.exists()):
    st.error("Missing files. Make sure model/model_artifacts.json and data/data.xlsx are in the repository.")
    st.stop()

ART = load_artifacts()
SPI_REF = ART["spi_reference"]
FEATURES, CATEGORICAL, NUMERIC = ART["all_features"], ART["categorical_features"], ART["numeric_features"]
DF = load_data(SPI_REF)
MODEL, MODEL_SOURCE = load_model(DF, FEATURES, CATEGORICAL, NUMERIC)
METRICS = pd.DataFrame(ART["metrics"])
BEST = ART["best_model_name"]

# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
PAGES = ["🏠 Overview", "🔎 Data Explorer", "🎯 Prediction Interface", "🌽 Recommendations", "📈 Model Performance"]
with st.sidebar:
    st.markdown("## 🌾 Drought Intelligence")
    st.caption("Agricultural Drought Risk Prediction and Recommendation System for Ethiopia")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"**Model:** {BEST}")
    st.caption(f"**Records:** {len(DF):,}  |  **Regions:** {DF['Region'].nunique()}")
    st.caption("Risk labels in the dataset are provisional and rule-based. Use results as decision support, "
               "not as an official drought declaration.")


# ----------------------------------------------------------------------------
# Page 1: Overview
# ----------------------------------------------------------------------------
def page_overview():
    hero("Drought Intelligence", "Predict agricultural drought risk and get crop and action advice for Ethiopian regions.")

    drought_share = (DF[TARGET_COLUMN] != "No Drought").mean() * 100
    best_row = METRICS[METRICS["Model"] == BEST].iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records", f"{len(DF):,}")
    c2.metric("Regions", DF["Region"].nunique())
    c3.metric("Locations", DF["Location"].nunique())
    c4.metric("Records with drought", f"{drought_share:.1f}%")
    c5.metric(f"{BEST} macro F1", f"{best_row['Macro F1']:.3f}")

    left, right = st.columns(2)
    counts = DF[TARGET_COLUMN].value_counts().reindex(RISK_ORDER).reset_index()
    counts.columns = ["Risk", "Records"]
    with left:
        fig = px.pie(counts, names="Risk", values="Records", hole=0.55, color="Risk",
                     color_discrete_map=RISK_COLORS, title="Drought risk classes (hover for details)")
        fig.update_traces(textinfo="percent+label")
        show_plot(fig)
    with right:
        by_region = (DF.groupby(["Region", TARGET_COLUMN]).size().reset_index(name="Records"))
        fig = px.bar(by_region, x="Region", y="Records", color=TARGET_COLUMN, color_discrete_map=RISK_COLORS,
                     category_orders={TARGET_COLUMN: RISK_ORDER}, title="Records by region and risk class")
        fig.update_layout(legend_title_text="Risk", xaxis_tickangle=-35)
        show_plot(fig)

    fig = px.box(DF, x=TARGET_COLUMN, y="Rainfall_mm", color=TARGET_COLUMN, color_discrete_map=RISK_COLORS,
                 category_orders={TARGET_COLUMN: RISK_ORDER}, points="outliers",
                 title="Rainfall by drought risk class", labels={TARGET_COLUMN: "", "Rainfall_mm": "Rainfall (mm)"})
    fig.update_layout(showlegend=False)
    show_plot(fig)

    st.markdown(
        '<div class="note-box"><b>How to use this dashboard:</b> explore the data, enter weather conditions in the '
        "<b>Prediction Interface</b>, then open <b>Recommendations</b> for suitable crops and actions. The "
        "<b>Model Performance</b> page explains how reliable the model is and what its limits are.</div>",
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Page 2: Data Explorer
# ----------------------------------------------------------------------------
def page_explorer():
    hero("Data Explorer", "Filter the dataset and explore rainfall, temperature and soil moisture by drought risk.")

    f1, f2, f3 = st.columns(3)
    regions = f1.multiselect("Region", sorted(DF["Region"].unique()), default=[])
    zones = f2.multiselect("Agro-ecological zone", sorted(DF["Agro_Ecological_Zone"].unique()), default=[])
    risks = f3.multiselect("Drought risk", RISK_ORDER, default=[])

    view = DF.copy()
    if regions:
        view = view[view["Region"].isin(regions)]
    if zones:
        view = view[view["Agro_Ecological_Zone"].isin(zones)]
    if risks:
        view = view[view[TARGET_COLUMN].isin(risks)]
    st.caption(f"Showing **{len(view):,}** of {len(DF):,} records")
    if view.empty:
        st.warning("No records match these filters.")
        return

    numeric_choices = {NICE[c]: c for c in NUMERIC}
    tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Relationships", "Correlation", "Data table"])

    with tab1:
        label = st.selectbox("Variable", list(numeric_choices), index=0)
        col = numeric_choices[label]
        fig = px.histogram(view, x=col, color=TARGET_COLUMN, color_discrete_map=RISK_COLORS, nbins=40,
                           barmode="overlay", opacity=0.75, category_orders={TARGET_COLUMN: RISK_ORDER},
                           labels={col: label}, title=f"Distribution of {label}")
        show_plot(fig)

    with tab2:
        a, b = st.columns(2)
        x_label = a.selectbox("X axis", list(numeric_choices), index=0)
        y_label = b.selectbox("Y axis", list(numeric_choices), index=5)
        fig = px.scatter(view, x=numeric_choices[x_label], y=numeric_choices[y_label], color=TARGET_COLUMN,
                         color_discrete_map=RISK_COLORS, category_orders={TARGET_COLUMN: RISK_ORDER},
                         hover_data=["Region", "Location", "Agro_Ecological_Zone"],
                         labels={numeric_choices[x_label]: x_label, numeric_choices[y_label]: y_label},
                         title=f"{y_label} vs {x_label} (hover over a point)")
        show_plot(fig)

    with tab3:
        corr = view[NUMERIC + [TARGET_ENCODED]].rename(columns=NICE | {TARGET_ENCODED: "Drought risk (0-2)"}).corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn_r", zmin=-1, zmax=1,
                        title="Correlation of numerical features", aspect="auto")
        fig.update_layout(height=620)
        show_plot(fig)

    with tab4:
        shown = ["Region", "Location", "Agro_Ecological_Zone"] + NUMERIC + [TARGET_COLUMN]
        show_table(view[shown].rename(columns=NICE | {TARGET_COLUMN: "Drought risk"}))
        st.download_button("Download filtered data (CSV)", view[shown].to_csv(index=False).encode("utf-8"),
                           file_name="filtered_drought_data.csv", mime="text/csv")


# ----------------------------------------------------------------------------
# Page 3: Prediction Interface
# ----------------------------------------------------------------------------
def page_prediction():
    hero("Prediction Interface", "Enter local weather conditions to estimate drought risk, including SPI 3-month.")
    rng = ART["numeric_ranges"]

    def slider(label, key, step, fmt="%.1f"):
        r = rng[key]
        return st.slider(label, float(r["min"]), float(r["max"]), float(round(r["median"], 1)), step=step, format=fmt)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Location")
        region = st.selectbox("Region", ART["categorical_options"]["Region"])
        zones = ART["zones_by_region"].get(region) or ART["categorical_options"]["Agro_Ecological_Zone"]
        zone = st.selectbox("Agro-ecological zone", zones)

        st.subheader("Weather and moisture")
        rainfall = slider("Rainfall (mm)", "Rainfall_mm", 5.0, "%.0f")
        c1, c2 = st.columns(2)
        with c1:
            max_t = slider("Max temperature (°C)", "Max_Temp_C", 0.1)
            humidity = slider("Humidity (%)", "Humidity_pct", 0.5)
            soil = slider("Soil moisture (%)", "Soil_Moisture_pct", 0.5)
        with c2:
            min_t = slider("Min temperature (°C)", "Min_Temp_C", 0.1)
            et = slider("Evapotranspiration (mm/day)", "Evapotranspiration_mm", 0.05, "%.2f")

        st.subheader("SPI 3-month")
        auto_spi = st.toggle("Calculate SPI 3-month from rainfall (proxy)", value=True)
        auto_value = (rainfall - SPI_REF["rain_mean"]) / SPI_REF["rain_std"]
        if auto_spi:
            spi = float(auto_value)
            st.caption(f"SPI 3-month (proxy) = **{spi:.2f}**. Negative values mean drier than the dataset average.")
        else:
            spi = st.slider("SPI 3-month", -3.0, 3.0, float(np.clip(round(auto_value, 1), -3.0, 3.0)), step=0.1)
        st.caption("SPI here is a rainfall z-score proxy, not the official SPI.")

    record = {"Region": region, "Agro_Ecological_Zone": zone, "Rainfall_mm": rainfall, "Max_Temp_C": max_t,
              "Min_Temp_C": min_t, "Humidity_pct": humidity, "Evapotranspiration_mm": et,
              "Soil_Moisture_pct": soil, "SPI_3_Month": spi}

    with right:
        st.subheader("Prediction")
        if max_t < min_t:
            st.error("Max temperature must be higher than or equal to min temperature.")
            return
        proba = predict_proba(MODEL, pd.DataFrame([record]), SPI_REF, FEATURES)[0]
        risk = RISK_ORDER[int(proba.argmax())]
        score = float((proba[1] * 0.5 + proba[2] * 1.0) * 100)

        st.markdown(
            f'<div class="risk-card" style="background:{RISK_COLORS[risk]}"><h2>{RISK_EMOJI[risk]} {risk}</h2>'
            f"<p>Confidence {proba.max() * 100:.1f}%  |  {region} / {zone}</p></div>", unsafe_allow_html=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=score, number={"suffix": " / 100"},
            title={"text": "Drought severity score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#263238"},
                   "steps": [{"range": [0, 33], "color": "#a5d6a7"}, {"range": [33, 66], "color": "#ffe082"},
                             {"range": [66, 100], "color": "#ef9a9a"}]}))
        gauge.update_layout(height=270)
        show_plot(gauge)

        prob_df = pd.DataFrame({"Risk": RISK_ORDER, "Probability": proba})
        fig = px.bar(prob_df, x="Probability", y="Risk", orientation="h", color="Risk",
                     color_discrete_map=RISK_COLORS, range_x=[0, 1], title="Class probabilities")
        fig.update_layout(showlegend=False, height=230)
        show_plot(fig)

    st.divider()
    st.subheader("Advice for this prediction")
    crops = lookup_crops(ART, zone, risk)
    a, b = st.columns([1, 1.6])
    with a:
        st.markdown("**Recommended crops**")
        st.markdown("".join(f'<span class="chip">{c.strip()}</span>' for c in crops.split(",")), unsafe_allow_html=True)
    with b:
        st.markdown("**Recommended actions**")
        st.markdown(f'<div class="action-card">{ART["actions_by_risk"][risk]}</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("What-if: how does rainfall change the risk?")
    grid = np.linspace(max(rng["Rainfall_mm"]["min"], 50), min(rng["Rainfall_mm"]["max"], 1500), 60)
    sweep = pd.DataFrame([record] * len(grid))
    sweep["Rainfall_mm"] = grid
    if auto_spi:
        sweep = sweep.drop(columns=["SPI_3_Month"])
    sweep_proba = predict_proba(MODEL, sweep, SPI_REF, FEATURES)
    long = pd.DataFrame({"Rainfall (mm)": np.repeat(grid, 3),
                         "Risk": RISK_ORDER * len(grid),
                         "Probability": sweep_proba.ravel()})
    fig = px.line(long, x="Rainfall (mm)", y="Probability", color="Risk", color_discrete_map=RISK_COLORS,
                  category_orders={"Risk": RISK_ORDER}, title="Predicted class probability across rainfall (other inputs fixed)")
    fig.add_vline(x=rainfall, line_dash="dash", line_color="#37474f", annotation_text="your input")
    show_plot(fig)


# ----------------------------------------------------------------------------
# Page 4: Recommendations
# ----------------------------------------------------------------------------
def page_recommendations():
    hero("Recommendations", "Crops and agricultural actions for each agro-ecological zone and drought risk level.")

    c1, c2 = st.columns(2)
    zone = c1.selectbox("Agro-ecological zone", ART["categorical_options"]["Agro_Ecological_Zone"])
    risk = c2.selectbox("Drought risk level", RISK_ORDER)

    st.markdown(f'<div class="risk-card" style="background:{RISK_COLORS[risk]}"><h2>{RISK_EMOJI[risk]} {risk} - {zone}</h2></div>',
                unsafe_allow_html=True)
    a, b = st.columns([1, 1.6])
    with a:
        st.markdown("#### 🌽 Recommended crops")
        crops = lookup_crops(ART, zone, risk)
        st.markdown("".join(f'<span class="chip">{c.strip()}</span>' for c in crops.split(",")), unsafe_allow_html=True)
        if f"{zone}|{risk}" not in ART["crops_by_zone_risk"]:
            st.caption("No records exist for this zone and risk combination, so general crops for this risk level are shown.")
    with b:
        st.markdown("#### 🚜 Recommended actions")
        st.markdown(f'<div class="action-card">{ART["actions_by_risk"][risk]}</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Crop matrix: zone by risk level")
    zones = ART["categorical_options"]["Agro_Ecological_Zone"]
    matrix = pd.DataFrame({r: [lookup_crops(ART, z, r) for z in zones] for r in RISK_ORDER}, index=zones)
    matrix.index.name = "Zone"
    try:
        st.dataframe(matrix, width="stretch")
    except TypeError:
        st.dataframe(matrix, use_container_width=True)

    st.subheader("Action plan by risk level")
    cols = st.columns(3)
    for col, r in zip(cols, RISK_ORDER):
        with col:
            st.markdown(f"**{RISK_EMOJI[r]} {r}**")
            st.markdown(f'<div class="action-card" style="border-left-color:{RISK_COLORS[r]}">{ART["actions_by_risk"][r]}</div>',
                        unsafe_allow_html=True)
    st.caption("Crop and action advice is rule-based guidance, not field-validated. Confirm with local agricultural extension offices.")


# ----------------------------------------------------------------------------
# Page 5: Model Performance
# ----------------------------------------------------------------------------
def page_performance():
    hero("Model Performance", "How the models compare, what drives predictions, and how far the results can be trusted.")
    st.caption(f"Loaded model source: {MODEL_SOURCE}")

    st.subheader("Model comparison (20% test set)")
    show_cols = ["Model", "CV Macro F1", "Accuracy", "Balanced Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    show_table(METRICS[show_cols].round(4))
    long = METRICS.melt(id_vars="Model", value_vars=["Accuracy", "Macro F1", "Balanced Accuracy"], var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", range_y=[0, 1.05],
                 title="Test-set metrics by model")
    show_plot(fig)

    left, right = st.columns(2)
    with left:
        st.subheader("Baseline: rainfall only")
        base = ART.get("baseline_rainfall_only")
        if base:
            best_row = METRICS[METRICS["Model"] == BEST].iloc[0]
            comp = pd.DataFrame({"Model": [f"{BEST} (all features)", "Rainfall-only rule"],
                                 "Macro F1": [best_row["Macro F1"], base["Macro F1"]],
                                 "CV Macro F1": [best_row["CV Macro F1"], base["CV Macro F1"]]})
            show_table(comp.round(4))
            st.caption("If the rainfall-only rule scores the same, the model adds little beyond rainfall thresholds.")
    with right:
        st.subheader("Unseen-location check")
        loc = ART.get("unseen_location_check")
        if loc:
            loc_df = pd.DataFrame(loc)
            show_table(loc_df.round(4))
            st.caption("Each fold holds out whole locations, so the model is tested on places it never saw in training.")

    st.subheader("Feature importance")
    try:
        imp = feature_importance(MODEL).head(12).iloc[::-1]
        fig = px.bar(x=imp.values, y=[NICE.get(i, i) for i in imp.index], orientation="h",
                     labels={"x": "Importance", "y": ""}, title=f"Top features ({MODEL_SOURCE})",
                     color_discrete_sequence=["#2e7d32"])
        show_plot(fig)
    except Exception:
        st.info("Feature importance is not available for this model.")

    st.subheader("Confusion matrix (same 20% test split as training)")
    try:
        from sklearn.metrics import confusion_matrix
        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(DF[FEATURES], DF[TARGET_ENCODED], test_size=0.20,
                                                stratify=DF[TARGET_ENCODED], random_state=42)
        cm = confusion_matrix(y_test, MODEL.predict(X_test), labels=[0, 1, 2])
        fig = px.imshow(cm, text_auto=True, x=RISK_ORDER, y=RISK_ORDER, color_continuous_scale="Greens",
                        labels=dict(x="Predicted", y="Actual", color="Records"), title="Actual vs predicted")
        show_plot(fig)
    except Exception:
        st.info("Confusion matrix could not be computed.")

    st.markdown(
        '<div class="note-box"><b>Read these results carefully.</b> The risk labels in this dataset were created by '
        "rainfall-based rules and have not been checked against official drought records, so near-perfect scores show "
        "that the model learned the rule, not that it predicts real droughts perfectly. Soil moisture, "
        "evapotranspiration and SPI are estimated proxies. For real-world use, validate with official drought records, "
        "station rainfall and satellite data (for example CHIRPS rainfall, NDVI, official SPI).</div>",
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
{"🏠 Overview": page_overview, "🔎 Data Explorer": page_explorer, "🎯 Prediction Interface": page_prediction,
 "🌽 Recommendations": page_recommendations, "📈 Model Performance": page_performance}[page]()
