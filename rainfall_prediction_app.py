
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

st.set_page_config(
    page_title="Rainfall Prediction System",
    page_icon="🌧️",
    layout="centered"
)

FEATURES = [
    "pressure", "maxtemp", "temparature", "mintemp", "dewpoint",
    "humidity", "cloud", "sunshine", "winddirection", "windspeed"
]

MODEL_FILE = Path("rainfall_model.joblib")
INFO_FILE = Path("rainfall_model_info.csv")
DATA_FILE = Path("Rainfall_data.csv")


@st.cache_resource
def train_models():
    df = pd.read_csv(DATA_FILE)

    df["rainfall"] = (
        df["rainfall"].astype(str).str.strip().str.lower()
        .map({"no": 0, "yes": 1})
    )

    X = df[FEATURES].copy()
    y = df["rainfall"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42))
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300, random_state=42, n_jobs=-1
            ))
        ]),
        "k-NN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf", probability=True, random_state=42
            ))
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingClassifier(random_state=42))
        ])
    }

    rows = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })
        fitted[name] = model

    results = pd.DataFrame(rows).sort_values(
        "F1-Score", ascending=False
    ).reset_index(drop=True)

    best_name = results.loc[0, "Model"]
    best_model = fitted[best_name]

    joblib.dump(best_model, MODEL_FILE)
    results.to_csv(INFO_FILE, index=False)

    return best_model, best_name, results, len(X_train), len(X_test)


st.title("🌧️ Rainfall Prediction System")
st.write(
    "Enter the current meteorological observations below to predict "
    "whether rainfall is expected: **Yes** or **No**."
)

if not DATA_FILE.exists():
    st.error(
        "Rainfall_data.csv was not found. Place the CSV file in the same "
        "folder as this application."
    )
    st.stop()

with st.spinner("Training/loading the rainfall prediction models..."):
    model, best_model_name, results, train_n, test_n = train_models()

with st.sidebar:
    st.header("Model Information")
    st.write(f"**Selected model:** {best_model_name}")
    st.write(f"**Training observations:** {train_n}")
    st.write(f"**Testing observations:** {test_n}")
    st.caption("Model selection criterion: highest F1-score")

    st.divider()
    st.subheader("Model comparison")
    st.dataframe(
        results.style.format({
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-Score": "{:.3f}",
            "ROC-AUC": "{:.3f}"
        }),
        use_container_width=True
    )

st.subheader("Meteorological Input")

c1, c2 = st.columns(2)

with c1:
    pressure = st.number_input(
        "Pressure", min_value=800.0, max_value=1200.0,
        value=1008.0, step=0.1,
        help="Atmospheric pressure. Use the same unit as the training dataset."
    )
    maxtemp = st.number_input(
        "Maximum Temperature", min_value=-20.0, max_value=60.0,
        value=30.0, step=0.1
    )
    temperature = st.number_input(
        "Temperature", min_value=-20.0, max_value=60.0,
        value=27.0, step=0.1
    )
    mintemp = st.number_input(
        "Minimum Temperature", min_value=-20.0, max_value=60.0,
        value=24.0, step=0.1
    )
    dewpoint = st.number_input(
        "Dew Point", min_value=-20.0, max_value=60.0,
        value=23.0, step=0.1
    )

with c2:
    humidity = st.number_input(
        "Humidity (%)", min_value=0.0, max_value=100.0,
        value=75.0, step=0.1
    )
    cloud = st.number_input(
        "Cloud Cover", min_value=0.0, max_value=100.0,
        value=70.0, step=0.1
    )
    sunshine = st.number_input(
        "Sunshine", min_value=0.0, max_value=24.0,
        value=5.0, step=0.1
    )
    winddirection = st.number_input(
        "Wind Direction", min_value=0.0, max_value=360.0,
        value=180.0, step=1.0
    )
    windspeed = st.number_input(
        "Wind Speed", min_value=0.0, max_value=200.0,
        value=10.0, step=0.1
    )

st.divider()

if st.button("🔍 Predict Rainfall", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "pressure": pressure,
        "maxtemp": maxtemp,
        "temparature": temperature,
        "mintemp": mintemp,
        "dewpoint": dewpoint,
        "humidity": humidity,
        "cloud": cloud,
        "sunshine": sunshine,
        "winddirection": winddirection,
        "windspeed": windspeed
    }])

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0, 1])

    if prediction == 1:
        st.success("🌧️ **Rainfall Prediction: YES**")
        st.metric("Probability of Rainfall", f"{probability * 100:.2f}%")
    else:
        st.info("☀️ **Rainfall Prediction: NO**")
        st.metric("Probability of Rainfall", f"{probability * 100:.2f}%")

    with st.expander("View input data"):
        st.dataframe(input_data, use_container_width=True)

st.caption(
    "This system predicts rainfall occurrence (Yes/No) from the ten "
    "meteorological features available in Rainfall_data.csv."
)
