"""Part D: Streamlit GUI for Multi-Modal Machine Learning Project.

Loads pre-trained saved models (no retraining inside the GUI) for:
- Part A: Numerical Regression (Car MSRP)
- Part B: Image Classification (Flowers Recognition)
- Part C: Arabic Text Classification (SANAD - Work in Progress)
"""

import unicodedata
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
PART_A_MODELS_DIR = GUI_DIR / "saved_models" / "part_a"
PART_B_MODELS_DIR = GUI_DIR / "saved_models" / "part_b"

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
    for key, fname in [
        ("logistic", "logistic_regression.joblib"),
        ("knn", "knn.joblib"),
        ("kmeans", "kmeans.joblib"),
    ]:
        fpath = PART_B_MODELS_DIR / fname
        if fpath.exists():
            artifacts[key] = joblib.load(fpath)
    return artifacts


# ---------------------------------------------------------------------------
# Part A inference helpers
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

    # 1. Linear Regression (Sklearn)
    lr_sk = artifacts["lr_sklearn"]
    pred_sk = float(lr_sk["model"].predict(lr_sk["scaler"].transform(X_np))[0])

    # 2. Linear Regression (NumPy from scratch)
    lr_np = artifacts["lr_numpy"]
    X_scaled_np = (X_np - lr_np["x_min"]) / lr_np["x_range"]
    y_scaled_np = np.dot(X_scaled_np, lr_np["weights"]) + lr_np["intercept"]
    pred_np = float((y_scaled_np * lr_np["y_range"] + lr_np["y_min"])[0])

    # 3. KNN Regressor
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
        return

    meta = artifacts["meta"]
    prep = artifacts["prep"]

    # Optional quick-fill from test set
    sample_df = meta["sample_test_cars"]
    use_sample = st.checkbox("Load a sample car from the Test set", value=False)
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

    with col2:
        engine_hp = st.number_input("Engine HP", min_value=40.0, max_value=1500.0, value=float(defaults["Engine HP"]), step=5.0)
        engine_cyl = st.number_input("Engine Cylinders", min_value=0, max_value=16, value=int(defaults["Engine Cylinders"]), step=1)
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

    with col3:
        doors = st.selectbox("Number of Doors", [2, 3, 4], index=[2, 3, 4].index(defaults["Number of Doors"]) if defaults["Number of Doors"] in [2, 3, 4] else 2)
        highway_mpg = st.number_input("Highway MPG", min_value=5, max_value=400, value=int(defaults["highway MPG"]), step=1)
        city_mpg = st.number_input("City MPG", min_value=5, max_value=400, value=int(defaults["city mpg"]), step=1)
        popularity = st.number_input("Popularity", min_value=0, max_value=10000, value=int(defaults["Popularity"]), step=50)
        valid_mkt = [m for m in defaults["Market Category"] if m in meta["market_categories"]]
        market_cats = st.multiselect(
            "Market Category",
            meta["market_categories"],
            default=valid_mkt or ["Unknown"],
        )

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
                delta = f"Error: ${val - actual_msrp:+,.0f}" if actual_msrp is not None else None
                col.metric(m_name, f"${val:,.2f}", delta=delta)
        else:
            val = preds[model_choice]
            delta = f"Actual: ${actual_msrp:,.2f} (Diff: ${val - actual_msrp:+,.2f})" if actual_msrp is not None else None
            st.metric(model_choice, f"${val:,.2f}", delta=delta)

    with st.expander("Part A Test Set Evaluation & Predicted vs Actual Plots"):
        rows = []
        for m_name, m_info in meta["metrics"].items():
            t = m_info["Test"]
            extra = ""
            if "best_k" in m_info:
                extra = f"k={m_info['best_k']}"
            elif "best_lr" in m_info:
                extra = f"lr={m_info['best_lr']}"
            rows.append({
                "Model": m_name,
                "Tuned Hyperparam": extra or "—",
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


def render_part_b_tab():
    st.header("Part B: Image Classification — Flowers Recognition")
    st.caption(f"Classes (5): {', '.join(c.capitalize() for c in FLOWER_CLASSES)}")

    b_models = load_part_b_artifacts()
    if not b_models:
        st.warning(
            "Part B saved models were not found in `part_d_gui/saved_models/part_b/`. "
            "The image dataset & `part_b_images/Output/prepared/` are not present in this workspace. "
            "Run `python part_d_gui/export_part_b_models.py` on the machine with the prepared Part B dataset "
            "to enable live model predictions here. Meanwhile, you can still test the exact Part B image "
            "preprocessing & 1,796-dim feature extraction below."
        )

    uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png", "webp"])
    model_options = [
        "Logistic Regression",
        "Logistic Regression (Ensemble)",
        "KNN Classifier",
        "KNN Classifier (Ensemble)",
        "K-Means Clustering",
        "K-Means (Ensemble)",
    ]
    selected_model = st.selectbox("Select Part B Model", model_options)

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        resized_img, norm_arr = preprocess_pil_image(pil_img)

        c1, c2 = st.columns(2)
        with c1:
            st.image(pil_img, caption=f"Original Image ({pil_img.size[0]}×{pil_img.size[1]})", use_container_width=True)
        with c2:
            st.image(resized_img, caption="Preprocessed (128×128 RGB)", use_container_width=True)

        with st.spinner("Extracting Part B features (HSV, Spatial HSV, RGB Blocks, LBP, HOG)..."):
            features = extract_image_features(norm_arr)
        x_feat = features.reshape(1, -1)

        st.info(
            f"Extracted feature vector: **{features.shape[0]} features** "
            f"(min={features.min():.4f}, max={features.max():.4f}, mean={features.mean():.4f})"
        )

        if not b_models:
            st.info("Upload complete and features extracted. Export Part B models to run classification.")
            return

        if st.button("Classify Flower", type="primary"):
            pred_label = None
            probs = None
            labels = None

            if selected_model.startswith("Logistic Regression"):
                if "logistic" not in b_models:
                    st.error("`logistic_regression.joblib` not found.")
                    return
                bundle = b_models["logistic"]
                labels = bundle["labels"]
                if "Ensemble" in selected_model:
                    pred_label = bundle["ensemble"].predict(x_feat)[0]
                    probs = bundle["ensemble"].predict_proba(x_feat)[0]
                else:
                    x_s = bundle["scaler"].transform(x_feat)
                    pred_label = bundle["model"].predict(x_s)[0]
                    probs = bundle["model"].predict_proba(x_s)[0]

            elif selected_model.startswith("KNN"):
                if "knn" not in b_models:
                    st.error("`knn.joblib` not found.")
                    return
                bundle = b_models["knn"]
                labels = bundle["labels"]
                x_knn = np.sqrt(np.maximum(x_feat, 0))
                if "Ensemble" in selected_model:
                    pred_label = bundle["ensemble"].predict(x_knn)[0]
                    probs = bundle["ensemble"].predict_proba(x_knn)[0]
                else:
                    x_pca = bundle["pca"].transform(bundle["scaler"].transform(x_knn))
                    pred_label = bundle["model"].predict(x_pca)[0]
                    probs = bundle["model"].predict_proba(x_pca)[0]

            elif selected_model.startswith("K-Means"):
                if "kmeans" not in b_models:
                    st.error("`kmeans.joblib` not found.")
                    return
                bundle = b_models["kmeans"]
                x_pca = bundle["pca"].transform(bundle["scaler"].transform(x_feat))
                cluster_id = int(bundle["model"].predict(x_pca)[0])
                if "Ensemble" in selected_model:
                    distances = bundle["model"].transform(x_pca)
                    x_aug = np.hstack([x_feat, distances])
                    pred_label = bundle["ensemble"].predict(x_aug)[0]
                    probs = bundle["ensemble"].predict_proba(x_aug)[0]
                    labels = bundle["ensemble"].classes_
                else:
                    pred_label = bundle["mapping"][cluster_id]
                    st.write(f"Assigned Cluster: **#{cluster_id}** → Mapped Class: **{pred_label}**")

            if pred_label is not None:
                st.success(f"Predicted Flower Class: **{str(pred_label).upper()}**")
                if probs is not None and labels is not None:
                    prob_df = pd.DataFrame({"Class": labels, "Probability": probs}).sort_values(
                        "Probability", ascending=False
                    )
                    st.bar_chart(prob_df.set_index("Class"))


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
