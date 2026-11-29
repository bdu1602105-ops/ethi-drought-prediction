# 🌾 Drought Intelligence – Ethiopia

Agricultural Drought Risk Prediction and Recommendation System for Ethiopia, built with Python, scikit-learn, XGBoost and Streamlit.

## Dashboard pages
1. **Overview** – key numbers, risk class distribution, risk by region, rainfall by risk
2. **Data Explorer** – filters, distributions, scatter plots, correlation heatmap, downloadable table
3. **Prediction Interface** – enter region, zone, rainfall, temperature, humidity, evapotranspiration, soil moisture and **SPI 3-month**; get the risk class, severity gauge, probabilities, crops, actions and a rainfall what-if chart
4. **Recommendations** – crops and actions by agro-ecological zone and risk level
5. **Model Performance** – model comparison, rainfall-only baseline, unseen-location check, feature importance, confusion matrix

Every page has an interactive banner and interactive Plotly charts.

## Repository structure
```
ethi-drought-prediction/
├── app.py                    # Streamlit dashboard
├── requirements.txt          # Python packages
├── README.md
├── .gitignore
├── .streamlit/config.toml    # theme
├── assets/                   # optional banner.jpg / banner.png
├── data/data.xlsx            # dataset (sheet: Enhanced_Dataset)
└── model/
    ├── drought_model.pkl     # trained model (preprocessing + XGBoost)
    └── model_artifacts.json  # settings, lookups and metrics used by the app
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload the **contents of this folder** to a GitHub repository (the `app.py` file must be visible in the repository root, or in the folder you choose below).
2. Go to https://share.streamlit.io and click **Create app**.
3. Choose the repository and branch, set **Main file path** to `app.py` (or `ethi-drought-prediction/app.py` if you uploaded the folder itself), and click **Deploy**.

## Using your own trained model
The training notebook (`Drought_Risk_Training.ipynb`) saves `outputs/drought_model.pkl` and `outputs/model_artifacts.json`. Copy both files into the `model/` folder.

A `.pkl` file only loads with the same scikit-learn and XGBoost versions used to train it. In Colab run
```python
import sklearn, xgboost; print(sklearn.__version__, xgboost.__version__)
```
and set those exact versions in `requirements.txt`. If the saved model cannot be loaded, the app automatically trains a Random Forest from `data/data.xlsx` so the dashboard still works, and the Model Performance page tells you which model is in use.

## Optional banner image
Put your project banner in `assets/banner.jpg` (or `.png`). It becomes the background of the banner on every page.

## Important limitations
- Risk labels in the dataset are **provisional and rule-based** (derived from approximate rainfall thresholds) and are not verified against official drought records. High scores show that the model learned this rule.
- Soil moisture, evapotranspiration and SPI 3-month are **estimated proxies**, not measured or official values.
- Crop and action recommendations are rule-based guidance. Confirm with local agricultural extension offices.
