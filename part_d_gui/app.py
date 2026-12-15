"""Part D: Streamlit GUI for Multi-Modal Machine Learning Project.

Loads pre-trained saved models (no retraining inside the GUI) for:
- Part A: Numerical Regression (Car MSRP)
- Part B: Image Classification (Flowers Recognition)
<<<<<<< HEAD
- Part C: Arabic Text Classification (SANAD - Work in Progress)
"""

import unicodedata
=======
- Part C: Arabic Text Classification (SANAD News Articles)
"""

import re
import sys
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from part_b_features import (
    FLOWER_CLASSES,
    extract_image_features,
    preprocess_pil_image,
)

GUI_DIR = Path(__file__).resolve().parent
<<<<<<< HEAD
PART_A_MODELS_DIR = GUI_DIR / "saved_models" / "part_a"
PART_B_MODELS_DIR = GUI_DIR / "saved_models" / "part_b"
=======
PROJECT_ROOT = GUI_DIR.parent
PART_A_MODELS_DIR = GUI_DIR / "saved_models" / "part_a"
PART_B_MODELS_DIR = GUI_DIR / "saved_models" / "part_b"
PART_B_DIR = PROJECT_ROOT / "part_b_images"
PART_C_DIR = PROJECT_ROOT / "part_c_text"

# Ensure Part B and Part C modules can be imported for joblib unpickling
for extra_path in (PART_B_DIR, PART_C_DIR / "src"):
    if extra_path.exists() and str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132

st.set_page_config(
    page_title="Multi-Modal ML Project — Part D GUI",
    page_icon="🤖",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached model & metadata loaders (load saved models only; no retraining)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_part_a_artifacts():
    if not (PART_A_MODELS_DIR / "metadata.joblib").exists():
        return None
    return {
        "prep": joblib.load(PART_A_MODELS_DIR / "preprocessing.joblib"),
        "lr_sklearn": joblib.load(PART_A_MODELS_DIR / "linear_regression_sklearn.joblib"),
        "lr_numpy": joblib.load(PART_A_MODELS_DIR / "linear_regression_numpy.joblib"),
        "knn": joblib.load(PART_A_MODELS_DIR / "knn_regressor.joblib"),
        "meta": joblib.load(PART_A_MODELS_DIR / "metadata.joblib"),
    }


@st.cache_resource
def load_part_b_artifacts():
    artifacts = {}
<<<<<<< HEAD
    for key, filename in [
        ("logistic", "logistic_regression.joblib"),
        ("knn", "knn.joblib"),
        ("kmeans", "kmeans.joblib"),
        ("stacking", "stacking_ensemble.joblib"),
        ("voting", "voting_ensemble.joblib"),
    ]:
        path = PART_B_MODELS_DIR / filename
        if path.exists():
            artifacts[key] = joblib.load(path)
    return artifacts


# ---------------------------------------------------------------------------
# Part A inference helpers
=======
    file_map = {
        "logistic": "logistic_regression.joblib",
        "knn": "knn.joblib",
        "kmeans": "kmeans.joblib",
        "stacking": "stacking_ensemble.joblib",
        "voting": "voting_ensemble.joblib",
    }
    for key, fname in file_map.items():
        fpath = PART_B_MODELS_DIR / fname
        if fpath.exists():
            artifacts[key] = joblib.load(fpath)
    return artifacts


@st.cache_resource
def load_part_c_artifacts():
    """Load Part C pipelines from part_c_text/models or saved_models/part_c."""
    candidate_dirs = [
        PART_C_DIR / "models",
        GUI_DIR / "saved_models" / "part_c",
    ]
    lr_path = next((d / "arabic_text_lr_pipeline.joblib" for d in candidate_dirs if (d / "arabic_text_lr_pipeline.joblib").exists()), None)
    svm_path = next((d / "arabic_text_svm_pipeline.joblib" for d in candidate_dirs if (d / "arabic_text_svm_pipeline.joblib").exists()), None)
    metrics_path = next(
        (p for p in [PART_C_DIR / "outputs" / "model_metrics.csv", GUI_DIR / "saved_models" / "part_c" / "model_metrics.csv"] if p.exists()),
        None,
    )

    if lr_path is None and svm_path is None:
        return None

    return {
        "lr": joblib.load(lr_path) if lr_path else None,
        "svm": joblib.load(svm_path) if svm_path else None,
        "metrics": pd.read_csv(metrics_path) if metrics_path else None,
    }


# ---------------------------------------------------------------------------
# Part A helpers
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
# ---------------------------------------------------------------------------
def encode_part_a_input(raw_row: dict, prep: dict) -> pd.DataFrame:
    df_in = pd.DataFrame([raw_row])
    low_card = prep["low_cardinality"]
    target_cols = prep["target_cols"]

    ohe_df = prep["ohe"].transform(df_in[low_card])
    te_df = prep["target_enc"].transform(df_in[target_cols])

    market_list = [[i.strip() for i in raw_row["Market Category"].split(",") if i.strip()]]
    mkt_df = pd.DataFrame(
        prep["mlb"].transform(market_list),
        columns=prep["mlb"].classes_,
        index=df_in.index,
    )

    combined = pd.concat(
        [df_in.drop(columns=low_card + target_cols + ["Market Category"]), ohe_df, te_df, mkt_df],
        axis=1,
    )
    return combined[prep["feature_cols"]].astype(float)


def predict_part_a(encoded_df: pd.DataFrame, artifacts: dict) -> dict[str, float]:
    X_np = encoded_df.to_numpy(dtype=float)

<<<<<<< HEAD
    # 1. Linear Regression (Sklearn)
    lr_sk = artifacts["lr_sklearn"]
    pred_sk = float(lr_sk["model"].predict(lr_sk["scaler"].transform(X_np))[0])

    # 2. Linear Regression (NumPy from scratch)
=======
    lr_sk = artifacts["lr_sklearn"]
    pred_sk = float(lr_sk["model"].predict(lr_sk["scaler"].transform(X_np))[0])

>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    lr_np = artifacts["lr_numpy"]
    X_scaled_np = (X_np - lr_np["x_min"]) / lr_np["x_range"]
    y_scaled_np = np.dot(X_scaled_np, lr_np["weights"]) + lr_np["intercept"]
    pred_np = float((y_scaled_np * lr_np["y_range"] + lr_np["y_min"])[0])

<<<<<<< HEAD
    # 3. KNN Regressor
=======
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    knn_bundle = artifacts["knn"]
    num_cols = artifacts["prep"]["knn_num_features"]
    X_knn = encoded_df.copy()
    X_knn[num_cols] = knn_bundle["scaler"].transform(X_knn[num_cols])
    pred_knn = float(knn_bundle["model"].predict(X_knn)[0])

    return {
        "Linear Regression (Sklearn)": pred_sk,
        "Linear Regression (NumPy)": pred_np,
        "KNN Regressor": pred_knn,
    }


# ---------------------------------------------------------------------------
<<<<<<< HEAD
# UI Tabs
# ---------------------------------------------------------------------------
def render_part_a_tab():
    st.header("Part A: Numerical Regression — Car MSRP Prediction")
    artifacts = load_part_a_artifacts()
    if artifacts is None:
        st.error(
            "Part A saved models were not found in `part_d_gui/saved_models/part_a/`. "
            "Run `python part_d_gui/export_part_a_models.py` first."
        )
=======
# Part B helpers
# ---------------------------------------------------------------------------
def get_sample_flower_images() -> dict[str, Path]:
    resized_dir = PART_B_DIR / "output" / "resized"
    samples = {}
    if resized_dir.exists():
        for cls_name in FLOWER_CLASSES:
            cls_dir = resized_dir / cls_name
            if cls_dir.exists():
                first_img = next(cls_dir.glob("*.*"), None)
                if first_img is not None:
                    samples[cls_name] = first_img
    return samples


def predict_part_b_single(model_name: str, x_feat: np.ndarray, b_models: dict) -> dict:
    if model_name == "Logistic Regression":
        bundle = b_models["logistic"]
        x_s = bundle["scaler"].transform(x_feat)
        pred = str(bundle["model"].predict(x_s)[0])
        probs = bundle["model"].predict_proba(x_s)[0]
        return {"pred": pred, "probs": probs, "classes": bundle["labels"], "note": f"C={bundle.get('best_c')}"}

    if model_name == "KNN Classifier":
        bundle = b_models["knn"]
        x_knn = np.sqrt(np.maximum(x_feat, 0))
        x_pca = bundle["pca"].transform(bundle["scaler"].transform(x_knn))
        pred = str(bundle["model"].predict(x_pca)[0])
        probs = bundle["model"].predict_proba(x_pca)[0]
        return {
            "pred": pred,
            "probs": probs,
            "classes": bundle["labels"],
            "note": f"k={bundle.get('best_k')}, PCA={bundle.get('best_components')}, {bundle.get('best_metric')}",
        }

    if model_name == "K-Means Clustering":
        bundle = b_models["kmeans"]
        x_pca = bundle["pca"].transform(bundle["scaler"].transform(x_feat))
        cluster_id = int(bundle["model"].predict(x_pca)[0])
        pred = str(bundle["mapping"][cluster_id])
        return {"pred": pred, "probs": None, "classes": None, "note": f"Cluster #{cluster_id} (k={bundle.get('best_k')})"}

    if model_name == "Stacking Ensemble":
        model = b_models["stacking"]
        pred = str(model.predict(x_feat)[0])
        probs = model.predict_proba(x_feat)[0]
        return {"pred": pred, "probs": probs, "classes": model.classes_, "note": "KNN + Logistic -> Meta LR"}

    if model_name == "Voting Ensemble":
        model = b_models["voting"]
        pred = str(model.predict(x_feat)[0])
        probs = model.predict_proba(x_feat)[0]
        return {"pred": pred, "probs": probs, "classes": model.classes_, "note": "Soft Voting (7 estimators)"}

    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------------------------
# Part C helpers (safe preprocessing preview even if arabic_stopwords.txt missing)
# ---------------------------------------------------------------------------
def clean_arabic_preview(text: str) -> str:
    try:
        from arabic_text_preprocessing import clean_text
        return clean_text(text)
    except Exception:
        # Fallback mirroring arabic_text_preprocessing.py when arabic_stopwords.txt is not on disk
        t = str(text).lower()
        t = re.sub(r"<[^>]+>", " ", t)
        t = re.sub(r"(https?://\S+|www\.\S+)", " ", t)
        t = re.sub(r"\S+@\S+", " ", t)
        t = re.sub(r"[\u0617-\u061A\u064B-\u0652\u0670]", "", t)
        t = t.replace("\u0640", "")
        t = re.sub(r"[إأآٱ]", "ا", t)
        t = t.replace("ى", "ي").replace("ة", "ه")
        t = re.sub(r"[^\u0621-\u064A\s]", " ", t)
        tokens = [w for w in t.split() if len(w) > 1]
        return " ".join(tokens)


# ---------------------------------------------------------------------------
# Render Tabs
# ---------------------------------------------------------------------------
def render_overview_tab(a_art, b_art, c_art):
    st.header("Project Overview & Model Summary")
    st.markdown(
        "End-to-end Machine Learning project covering **Numerical Regression (Part A)**, "
        "**Image Classification (Part B)**, and **Arabic Text Classification (Part C)**, "
        "wrapped in this **Streamlit GUI (Part D)** using saved models only."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Part A: Numerical")
        st.caption("Car Features & MSRP (~11,183 rows)")
        if a_art:
            st.success("3 Saved Models Ready")
            for name, m in a_art["meta"]["metrics"].items():
                st.write(f"- **{name}**: R² = `{m['Test']['R2']:.4f}`")
        else:
            st.warning("Models not exported yet.")

    with c2:
        st.subheader("Part B: Images")
        st.caption("Flowers Recognition (5 classes, 1,796 features)")
        if b_art:
            st.success(f"{len(b_art)} Saved Models Ready")
            labels_map = [
                ("Logistic Regression", b_art.get("logistic", {}).get("test_accuracy") if isinstance(b_art.get("logistic"), dict) else None),
                ("KNN Classifier", b_art.get("knn", {}).get("test_accuracy") if isinstance(b_art.get("knn"), dict) else None),
                ("K-Means Clustering", b_art.get("kmeans", {}).get("test_accuracy") if isinstance(b_art.get("kmeans"), dict) else None),
                ("Stacking Ensemble", getattr(b_art.get("stacking"), "test_accuracy", None)),
                ("Voting Ensemble", getattr(b_art.get("voting"), "test_accuracy", None)),
            ]
            for name, acc in labels_map:
                if acc is not None:
                    st.write(f"- **{name}**: Acc = `{acc:.2%}`")
        else:
            st.warning("Models not exported yet.")

    with c3:
        st.subheader("Part C: Arabic Text")
        st.caption("SANAD Arabic News (7 classes, TF-IDF 30k)")
        if c_art:
            st.success("Saved Pipelines Ready")
            if c_art["metrics"] is not None:
                for _, row in c_art["metrics"].iterrows():
                    st.write(f"- **{row['model']}**: Acc = `{row['test_accuracy']:.2%}`")
        else:
            st.info("Awaiting saved `.joblib` pipelines from `part_c_text/models/` (run `arabic_text_classification_en_updated.ipynb` with `Raw_Data.csv`).")


def render_part_a_tab(artifacts):
    st.header("Part A: Numerical Regression — Car MSRP Prediction")
    if artifacts is None:
        st.error("Part A saved models not found. Run `python part_d_gui/export_part_a_models.py`.")
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
        return

    meta = artifacts["meta"]
    prep = artifacts["prep"]
<<<<<<< HEAD

    # Optional quick-fill from test set
    sample_df = meta["sample_test_cars"]
    use_sample = st.checkbox("Load a sample car from the Test set", value=False)
=======
    sample_df = meta["sample_test_cars"]

    use_sample = st.checkbox("Load a sample car from the Test set", value=True)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    actual_msrp = None
    defaults = {
        "Make": meta["makes"][0],
        "Model": meta["make_models"][meta["makes"][0]][0],
        "Year": 2016,
        "Engine Fuel Type": meta["fuel_types"][0],
        "Engine HP": 250.0,
        "Engine Cylinders": 6,
        "Transmission Type": meta["transmissions"][0],
        "Driven_Wheels": meta["driven_wheels"][0],
        "Number of Doors": 4,
        "Vehicle Size": meta["vehicle_sizes"][0],
        "Vehicle Style": meta["vehicle_styles"][0],
        "Market Category": ["Unknown"],
        "highway MPG": 28,
        "city mpg": 20,
        "Popularity": 1500,
    }

    if use_sample:
        idx = st.selectbox(
            "Choose Test Sample",
            options=list(range(len(sample_df))),
            format_func=lambda i: (
                f"#{i + 1}: {int(sample_df.loc[i, 'Year'])} "
                f"{sample_df.loc[i, 'Make']} {sample_df.loc[i, 'Model']} "
                f"(Actual: ${sample_df.loc[i, 'MSRP']:,.0f})"
            ),
        )
        row = sample_df.loc[idx]
        actual_msrp = float(row["MSRP"])
        defaults = {
            "Make": row["Make"],
            "Model": row["Model"],
            "Year": int(row["Year"]),
            "Engine Fuel Type": row["Engine Fuel Type"],
            "Engine HP": float(row["Engine HP"]),
            "Engine Cylinders": int(row["Engine Cylinders"]),
            "Transmission Type": row["Transmission Type"],
            "Driven_Wheels": row["Driven_Wheels"],
            "Number of Doors": int(row["Number of Doors"]),
            "Vehicle Size": row["Vehicle Size"],
            "Vehicle Style": row["Vehicle Style"],
            "Market Category": [m.strip() for m in str(row["Market Category"]).split(",") if m.strip()],
            "highway MPG": int(row["highway MPG"]),
            "city mpg": int(row["city mpg"]),
            "Popularity": int(row["Popularity"]),
        }

    col1, col2, col3 = st.columns(3)
    with col1:
        make = st.selectbox("Make", meta["makes"], index=meta["makes"].index(defaults["Make"]))
        models_for_make = meta["make_models"].get(make, [defaults["Model"]])
        model_idx = models_for_make.index(defaults["Model"]) if defaults["Model"] in models_for_make else 0
        car_model = st.selectbox("Model", models_for_make, index=model_idx)
        year = st.number_input("Year", min_value=meta["year_min"], max_value=meta["year_max"] + 5, value=defaults["Year"])
<<<<<<< HEAD
        fuel_type = st.selectbox(
            "Engine Fuel Type",
            meta["fuel_types"],
            index=meta["fuel_types"].index(defaults["Engine Fuel Type"]),
        )
        vehicle_style = st.selectbox(
            "Vehicle Style",
            meta["vehicle_styles"],
            index=meta["vehicle_styles"].index(defaults["Vehicle Style"]),
        )
=======
        fuel_type = st.selectbox("Engine Fuel Type", meta["fuel_types"], index=meta["fuel_types"].index(defaults["Engine Fuel Type"]))
        vehicle_style = st.selectbox("Vehicle Style", meta["vehicle_styles"], index=meta["vehicle_styles"].index(defaults["Vehicle Style"]))
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132

    with col2:
        engine_hp = st.number_input("Engine HP", min_value=40.0, max_value=1500.0, value=float(defaults["Engine HP"]), step=5.0)
        engine_cyl = st.number_input("Engine Cylinders", min_value=0, max_value=16, value=int(defaults["Engine Cylinders"]), step=1)
<<<<<<< HEAD
        transmission = st.selectbox(
            "Transmission Type",
            meta["transmissions"],
            index=meta["transmissions"].index(defaults["Transmission Type"]),
        )
        driven_wheels = st.selectbox(
            "Driven Wheels",
            meta["driven_wheels"],
            index=meta["driven_wheels"].index(defaults["Driven_Wheels"]),
        )
        vehicle_size = st.selectbox(
            "Vehicle Size",
            meta["vehicle_sizes"],
            index=meta["vehicle_sizes"].index(defaults["Vehicle Size"]),
        )
=======
        transmission = st.selectbox("Transmission Type", meta["transmissions"], index=meta["transmissions"].index(defaults["Transmission Type"]))
        driven_wheels = st.selectbox("Driven Wheels", meta["driven_wheels"], index=meta["driven_wheels"].index(defaults["Driven_Wheels"]))
        vehicle_size = st.selectbox("Vehicle Size", meta["vehicle_sizes"], index=meta["vehicle_sizes"].index(defaults["Vehicle Size"]))
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132

    with col3:
        doors = st.selectbox("Number of Doors", [2, 3, 4], index=[2, 3, 4].index(defaults["Number of Doors"]) if defaults["Number of Doors"] in [2, 3, 4] else 2)
        highway_mpg = st.number_input("Highway MPG", min_value=5, max_value=400, value=int(defaults["highway MPG"]), step=1)
        city_mpg = st.number_input("City MPG", min_value=5, max_value=400, value=int(defaults["city mpg"]), step=1)
        popularity = st.number_input("Popularity", min_value=0, max_value=10000, value=int(defaults["Popularity"]), step=50)
        valid_mkt = [m for m in defaults["Market Category"] if m in meta["market_categories"]]
<<<<<<< HEAD
        market_cats = st.multiselect(
            "Market Category",
            meta["market_categories"],
            default=valid_mkt or ["Unknown"],
        )
=======
        market_cats = st.multiselect("Market Category", meta["market_categories"], default=valid_mkt or ["Unknown"])
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132

    model_choice = st.radio(
        "Select Model",
        ["Compare All Models", "Linear Regression (Sklearn)", "Linear Regression (NumPy)", "KNN Regressor"],
        horizontal=True,
    )

    if st.button("Predict MSRP", type="primary"):
        raw_input = {
            "Make": make,
            "Model": car_model,
            "Year": year,
            "Engine Fuel Type": fuel_type,
            "Engine HP": engine_hp,
            "Engine Cylinders": engine_cyl,
            "Transmission Type": transmission,
            "Driven_Wheels": driven_wheels,
            "Number of Doors": doors,
            "Market Category": ",".join(market_cats) if market_cats else "Unknown",
            "Vehicle Size": vehicle_size,
            "Vehicle Style": vehicle_style,
            "highway MPG": highway_mpg,
            "city mpg": city_mpg,
            "Popularity": popularity,
        }
        encoded = encode_part_a_input(raw_input, prep)
        preds = predict_part_a(encoded, artifacts)

        st.subheader("Prediction Results")
        if model_choice == "Compare All Models":
            cols = st.columns(3)
            for col, (m_name, val) in zip(cols, preds.items()):
<<<<<<< HEAD
                delta = f"Error: ${val - actual_msrp:+,.0f}" if actual_msrp is not None else None
=======
                delta = f"Diff: ${val - actual_msrp:+,.0f}" if actual_msrp is not None else None
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
                col.metric(m_name, f"${val:,.2f}", delta=delta)
        else:
            val = preds[model_choice]
            delta = f"Actual: ${actual_msrp:,.2f} (Diff: ${val - actual_msrp:+,.2f})" if actual_msrp is not None else None
            st.metric(model_choice, f"${val:,.2f}", delta=delta)

    with st.expander("Part A Test Set Evaluation & Predicted vs Actual Plots"):
        rows = []
        for m_name, m_info in meta["metrics"].items():
            t = m_info["Test"]
<<<<<<< HEAD
            extra = ""
            if "best_k" in m_info:
                extra = f"k={m_info['best_k']}"
            elif "best_lr" in m_info:
                extra = f"lr={m_info['best_lr']}"
            rows.append({
                "Model": m_name,
                "Tuned Hyperparam": extra or "—",
=======
            extra = f"k={m_info['best_k']}" if "best_k" in m_info else (f"lr={m_info['best_lr']}" if "best_lr" in m_info else "—")
            rows.append({
                "Model": m_name,
                "Tuned Hyperparam": extra,
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
                "Test MAE ($)": round(t["MAE"], 2),
                "Test RMSE ($)": round(t["RMSE"], 2),
                "Test R²": round(t["R2"], 4),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        plot_data = meta["test_plot_data"]
        y_test = plot_data["y_test"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, m_name in zip(axes, ["Linear Regression (Sklearn)", "Linear Regression (NumPy)", "KNN Regressor"]):
            y_pred = plot_data[m_name]
            ax.scatter(y_test, y_pred, alpha=0.35, s=12)
            lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
            ax.plot(lims, lims, "r--", linewidth=1.5)
            ax.set_title(m_name, fontsize=10)
            ax.set_xlabel("Actual MSRP")
            ax.set_ylabel("Predicted MSRP")
        plt.tight_layout()
        st.pyplot(fig)


<<<<<<< HEAD
def render_part_b_tab():
    st.header("Part B: Image Classification — Flowers Recognition")
    st.caption(f"Classes: {', '.join(c.capitalize() for c in FLOWER_CLASSES)}")

    artifacts = load_part_b_artifacts()
    if not artifacts:
        st.warning("Part B models are not exported yet. Run `python part_d_gui/export_part_b_models.py` from the project root.")

    uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png", "webp"])
    available_models = {
        "K-Nearest Neighbors": "knn",
        "Logistic Regression": "logistic",
        "K-Means Clustering": "kmeans",
        "Stacking Ensemble": "stacking",
        "Voting Ensemble": "voting",
    }
    model_name = st.selectbox("Select Model", list(available_models))

    if uploaded is None:
        st.info("Upload an image to classify it.")
        return

    try:
        image = Image.open(uploaded)
        resized, normalized = preprocess_pil_image(image)
    except Exception as exc:
        st.error(f"Could not read this image: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption=f"Original ({image.width}×{image.height})", use_container_width=True)
    with col2:
        st.image(resized, caption="Resized to 128×128 RGB", use_container_width=True)

    with st.spinner("Extracting image features..."):
        features = extract_image_features(normalized).reshape(1, -1)

    st.caption(f"Extracted {features.shape[1]} features.")

    if not artifacts:
        return
    key = available_models[model_name]
    if key not in artifacts:
        st.error(f"The {model_name} artifact is missing. Re-run the Part B export script.")
        return

    if st.button("Classify Flower", type="primary"):
        bundle = artifacts[key]
        if key == "knn":
            prediction = bundle["model"].predict(
                bundle["pca"].transform(bundle["scaler"].transform(np.sqrt(np.maximum(features, 0))))
            )[0]
            probabilities = bundle["model"].predict_proba(
                bundle["pca"].transform(bundle["scaler"].transform(np.sqrt(np.maximum(features, 0))))
            )[0]
            labels = bundle["model"].classes_
        elif key == "logistic":
            scaled = bundle["scaler"].transform(features)
            prediction = bundle["model"].predict(scaled)[0]
            probabilities = bundle["model"].predict_proba(scaled)[0]
            labels = bundle["model"].classes_
        elif key == "kmeans":
            scaled = bundle["scaler"].transform(features)
            reduced = bundle["pca"].transform(scaled)
            cluster = int(bundle["model"].predict(reduced)[0])
            prediction = bundle["mapping"][cluster]
            probabilities = None
            labels = None
            st.write(f"Assigned cluster: **{cluster}**")
        else:
            prediction = bundle.predict(features)[0]
            probabilities = bundle.predict_proba(features)[0]
            labels = bundle.classes_

        st.success(f"Predicted flower: **{str(prediction).upper()}**")
        if probabilities is not None:
            probability_df = pd.DataFrame({"Class": labels, "Probability": probabilities})
            probability_df = probability_df.sort_values("Probability", ascending=False)
            st.bar_chart(probability_df.set_index("Class"))

    with st.expander("Model test results"):
        for display, artifact_key in available_models.items():
            if artifact_key not in artifacts:
                continue

            artifact = artifacts[artifact_key]
            if isinstance(artifact, dict):
                score = artifact.get("test_accuracy")
            else:
                # Ensemble estimators store test accuracy as an attribute.
                score = getattr(artifact, "test_accuracy", None)

            if score is not None:
                st.write(f"**{display}:** {score:.2%}")


def render_part_c_tab():
    st.header("Part C: Arabic Text Classification — SANAD Dataset")
    st.warning("Status: **Work in Progress** — EDA & Unicode NFKC normalization are implemented; full cleaning, TF-IDF/BoW, and model training are pending.")

    st.subheader("Current Progress Checklist")
    st.markdown(
        """
        - ✅ **Dataset Selected:** SANAD (Single-label Arabic News Articles) — 7 classes (*Culture, Finance, Medical, Politics, Religion, Sports, Tech*)
        - ✅ **Exploratory Data Analysis:** Completed in `part_c_text/Preprocessing & Cleaning/01_eda_organized_with_decisions_EN.ipynb`
        - ✅ **Unicode NFKC Normalization:** Implemented in `part_c_text/Preprocessing & Cleaning/text_cleaning.py` & `Text_Cleaning.ipynb`
        - 🔄 **NLTK Arabic Stopwords Setup:** Started in `part_c_text/notebook/project.ipynb`
        - ⏳ **Pending:** Full text cleaning pipeline, Bag of Words / TF-IDF feature extraction, Logistic Regression & Linear SVM training & model saving
        """
    )

    st.subheader("Preview: Arabic Unicode NFKC Normalization (Implemented in Part C)")
    sample_text = st.text_area(
        "Enter Arabic news text to preview Part C's current normalization step:",
        value="أعلنت وزارة المالية اليوم عن خطة جديدة لدعم الاقتصاد الوطني لعام ٢٠٢٦.",
        height=120,
    )

    if st.button("Run NFKC Normalization Preview"):
        normalized = unicodedata.normalize("NFKC", sample_text)
        already_norm = sample_text == normalized
        st.write(f"Already NFKC normalized? **{'Yes' if already_norm else 'No (normalized below)'}**")
        st.text_area("Normalized Output", value=normalized, height=100, disabled=True)

    st.button("Predict Text Category (Pending Part C Models)", disabled=True)


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
st.title("Multi-Modal Machine Learning Project — Part D (GUI)")
st.markdown(
    "Interactive Streamlit interface wrapping our trained models for **Numerical Regression (Part A)**, "
    "**Image Classification (Part B)**, and **Arabic Text Classification (Part C — In Progress)**."
)

tab_a, tab_b, tab_c = st.tabs([
    "Part A: Numerical (Car MSRP)",
    "Part B: Images (Flowers)",
    "Part C: Text (Arabic News - WIP)",
])

with tab_a:
    render_part_a_tab()

with tab_b:
    render_part_b_tab()

with tab_c:
    render_part_c_tab()
=======
def render_part_b_tab(b_models):
    st.header("Part B: Image Classification — Flowers Recognition")
    st.caption(f"5 Classes: {', '.join(c.capitalize() for c in FLOWER_CLASSES)}")

    if not b_models:
        st.warning("Part B saved models not found in `part_d_gui/saved_models/part_b/`. Run `python part_b_images/Models/Training_part_b_models.py`.")

    samples = get_sample_flower_images()
    source_mode = st.radio(
        "Image Source",
        ["Upload Image", "Use Dataset Sample"] if samples else ["Upload Image"],
        horizontal=True,
    )

    pil_img = None
    true_label = None
    if source_mode == "Upload Image":
        uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            pil_img = Image.open(uploaded)
    else:
        chosen_cls = st.selectbox("Choose Sample Flower Class", list(samples.keys()), format_func=str.capitalize)
        pil_img = Image.open(samples[chosen_cls])
        true_label = chosen_cls

    available_models = []
    if "voting" in b_models:
        available_models.append("Voting Ensemble")
    if "stacking" in b_models:
        available_models.append("Stacking Ensemble")
    if "logistic" in b_models:
        available_models.append("Logistic Regression")
    if "knn" in b_models:
        available_models.append("KNN Classifier")
    if "kmeans" in b_models:
        available_models.append("K-Means Clustering")
    if len(available_models) > 1:
        available_models.insert(0, "Compare All Models")

    selected_model = st.selectbox("Select Model", available_models or ["No models loaded"])

    if pil_img is not None:
        resized_img, norm_arr = preprocess_pil_image(pil_img)
        c1, c2 = st.columns(2)
        with c1:
            cap = f"Original ({pil_img.size[0]}×{pil_img.size[1]})" + (f" — True: {true_label}" if true_label else "")
            st.image(pil_img, caption=cap, use_container_width=True)
        with c2:
            st.image(resized_img, caption="Preprocessed (128×128 RGB)", use_container_width=True)

        with st.spinner("Extracting 1,796 Part B features (HSV, Spatial HSV, RGB Blocks, LBP, HOG)..."):
            features = extract_image_features(norm_arr)
        x_feat = features.reshape(1, -1)

        if b_models and st.button("Classify Flower", type="primary"):
            if selected_model == "Compare All Models":
                comp_rows = []
                for m_name in [m for m in available_models if m != "Compare All Models"]:
                    res = predict_part_b_single(m_name, x_feat, b_models)
                    conf = f"{res['probs'].max():.1%}" if res["probs"] is not None else "Cluster mapping"
                    comp_rows.append({"Model": m_name, "Prediction": res["pred"].capitalize(), "Confidence": conf, "Details": res["note"]})
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
            else:
                res = predict_part_b_single(selected_model, x_feat, b_models)
                st.success(f"Predicted Flower Class: **{res['pred'].upper()}** ({res['note']})")
                if res["probs"] is not None:
                    prob_df = pd.DataFrame({"Class": res["classes"], "Probability": res["probs"]}).sort_values("Probability", ascending=False)
                    st.bar_chart(prob_df.set_index("Class"))

    if b_models:
        with st.expander("Part B Saved Models Test Accuracy"):
            acc_rows = []
            for key, label in [
                ("logistic", "Logistic Regression"),
                ("knn", "KNN Classifier"),
                ("kmeans", "K-Means Clustering"),
                ("stacking", "Stacking Ensemble"),
                ("voting", "Voting Ensemble"),
            ]:
                if key in b_models:
                    obj = b_models[key]
                    acc = obj.get("test_accuracy") if isinstance(obj, dict) else getattr(obj, "test_accuracy", None)
                    if acc is not None:
                        acc_rows.append({"Model": label, "Test Accuracy": f"{acc:.2%}"})
            if acc_rows:
                st.dataframe(pd.DataFrame(acc_rows), use_container_width=True, hide_index=True)


def render_part_c_tab(c_models):
    st.header("Part C: Arabic Text Classification — SANAD Dataset")
    st.caption("7 Classes: Culture, Finance, Medical, Politics, Religion, Sports, Tech | TF-IDF (30,000 features, 1–2 ngrams)")

    sample_texts = {
        "Sports (رياضة)": "فاز فريق الأهلي على الزمالك بنتيجة ثلاثة أهداف مقابل هدف في نهائي كأس مصر وسط حضور جماهيري كبير.",
        "Finance (اقتصاد)": "أعلن البنك المركزي اليوم ارتفاع احتياطي النقد الأجنبي واستقرار سعر الصرف مع نمو الاستثمارات.",
        "Tech (تكنولوجيا)": "أطلقت شركة تقنية حديثة نموذج ذكاء اصطناعي جديد لتحليل البيانات بسرعة فائقة وتحسين أمن المعلومات.",
        "Medical (طب)": "أكدت وزارة الصحة أهمية الفحص المبكر واللقاحات الدورية للوقاية من الأمراض الموسمية المزمنة.",
        "Custom Text": "",
    }

    preset = st.selectbox("Choose a sample Arabic news text (or Custom Text)", list(sample_texts.keys()))
    user_text = st.text_area("Arabic News Text", value=sample_texts[preset], height=130)

    cleaned = clean_arabic_preview(user_text)
    with st.expander("Preview Arabic Preprocessing Output (clean_text)"):
        st.write(cleaned or "_Empty after cleaning_")

    if c_models is None:
        st.info(
            "Saved Part C pipelines (`arabic_text_lr_pipeline.joblib` / `arabic_text_svm_pipeline.joblib`) "
            "were not found in `part_c_text/models/` or `part_d_gui/saved_models/part_c/`. "
            "Run `part_c_text/notebook/arabic_text_classification_en_updated.ipynb` with `Raw_Data.csv` in `part_c_text/src/` "
            "to generate them — this GUI will load them automatically."
        )
        return

    model_opts = []
    if c_models["lr"] is not None and c_models["svm"] is not None:
        model_opts.append("Compare Both Models")
    if c_models["lr"] is not None:
        model_opts.append("Logistic Regression")
    if c_models["svm"] is not None:
        model_opts.append("Linear SVM")

    chosen = st.radio("Select Part C Model", model_opts, horizontal=True)

    if st.button("Classify Arabic Text", type="primary"):
        if not user_text.strip():
            st.warning("Please enter Arabic text first.")
            return

        if chosen in ("Compare Both Models", "Logistic Regression") and c_models["lr"] is not None:
            lr_pipe = c_models["lr"]
            lr_pred = lr_pipe.predict([user_text])[0]
            lr_probs = lr_pipe.predict_proba([user_text])[0]
            st.subheader(f"Logistic Regression → **{lr_pred}**")
            st.bar_chart(pd.DataFrame({"Category": lr_pipe.classes_, "Probability": lr_probs}).set_index("Category"))

        if chosen in ("Compare Both Models", "Linear SVM") and c_models["svm"] is not None:
            svm_pipe = c_models["svm"]
            svm_pred = svm_pipe.predict([user_text])[0]
            scores = svm_pipe.decision_function([user_text])[0]
            st.subheader(f"Linear SVM → **{svm_pred}**")
            st.bar_chart(pd.DataFrame({"Category": svm_pipe.classes_, "Decision Score": scores}).set_index("Category"))

    if c_models["metrics"] is not None:
        with st.expander("Part C Model Evaluation Metrics"):
            st.dataframe(c_models["metrics"], use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main Layout
# ---------------------------------------------------------------------------
part_a_art = load_part_a_artifacts()
part_b_art = load_part_b_artifacts()
part_c_art = load_part_c_artifacts()

with st.sidebar:
    st.title("Part D — GUI Status")
    st.write("**Part A (Numerical):**", "✅ Loaded" if part_a_art else "❌ Missing")
    st.write("**Part B (Images):**", f"✅ {len(part_b_art)}/5 Loaded" if part_b_art else "❌ Missing")
    st.write("**Part C (Arabic Text):**", "✅ Loaded" if part_c_art else "⏳ Pending `.joblib`")
    st.divider()
    st.caption("All predictions use pre-trained saved models with zero retraining inside the GUI.")

st.title("Multi-Modal Machine Learning Project — Part D (GUI)")

tab_ov, tab_a, tab_b, tab_c = st.tabs([
    "Overview & Summary",
    "Part A: Numerical (Car MSRP)",
    "Part B: Images (Flowers)",
    "Part C: Text (Arabic News)",
])

with tab_ov:
    render_overview_tab(part_a_art, part_b_art, part_c_art)

with tab_a:
    render_part_a_tab(part_a_art)

with tab_b:
    render_part_b_tab(part_b_art)

with tab_c:
    render_part_c_tab(part_c_art)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
