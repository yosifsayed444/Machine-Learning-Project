"""Export trained Part A models and preprocessing artifacts for the Part D GUI.

<<<<<<< HEAD
This script reproduces the exact data split, preprocessing, and model training
from `part_a_numerical/` without modifying any files in `part_a_numerical/`.
=======
Reproduces the exact data split, preprocessing, and encoded-stage outlier filter
(MSRP <= 600,000) from `part_a_numerical/Preprocessing & Cleaning/preprocessing&cleaning.ipynb`
without modifying any files in `part_a_numerical/`.
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
All artifacts are saved to `part_d_gui/saved_models/part_a/`.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
<<<<<<< HEAD
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
=======
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
from sklearn.preprocessing import (
    MinMaxScaler,
    MultiLabelBinarizer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)


class LinearRegressionNumPy:
    """From-scratch Linear Regression using gradient descent (mirrors Part A)."""

    def __init__(self, learning_rate=0.01, max_iterations=1000):
        self.max_iters = max_iterations
        self.learning_rate = learning_rate
        self.weights, self.intercept = None, None
        self.x_min, self.x_range = None, None
        self.y_min, self.y_range = None, None

    def _func_derv(self, x, t, weights):
        rows = x.shape[0]
        y_pred = np.dot(x, weights)
        error = y_pred - t
        return x.T.dot(error) / rows

    def _gradient_descent(self, X, t):
        _, columns = X.shape
        current_weights = np.zeros(columns)
        for _ in range(self.max_iters):
            gradient = self._func_derv(X, t, current_weights)
            current_weights -= gradient * self.learning_rate
        self.intercept = current_weights[0]
        self.weights = current_weights[1:]

    def _scale_x(self, X):
        return (X - self.x_min) / self.x_range

    def fit(self, X, t):
        self.x_min = X.min(axis=0)
        self.x_range = X.max(axis=0) - self.x_min
        self.x_range[self.x_range == 0] = 1

        self.y_min = t.min()
        self.y_range = t.max() - self.y_min
        if self.y_range == 0:
            self.y_range = 1

        X_scaled = self._scale_x(X)
        t_scaled = (t - self.y_min) / self.y_range
        X_scaled = np.hstack((np.ones((X_scaled.shape[0], 1)), X_scaled))
        self._gradient_descent(X_scaled, t_scaled)

    def predict(self, X):
        X_scaled = self._scale_x(X)
        y_scaled = np.dot(X_scaled, self.weights) + self.intercept
        return y_scaled * self.y_range + self.y_min


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
<<<<<<< HEAD
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}
=======
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132


def main():
    repo_root = Path(__file__).resolve().parent.parent
    raw_csv = repo_root / "part_a_numerical" / "Dataset" / "car dataset.csv"
    out_dir = Path(__file__).resolve().parent / "saved_models" / "part_a"
    out_dir.mkdir(parents=True, exist_ok=True)

<<<<<<< HEAD
    # 1. Load and clean raw dataset exactly as in preprocessing&cleaning.py
=======
    # 1. Load & clean raw dataset (matches preprocessing&cleaning.ipynb)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    df = pd.read_csv(raw_csv)
    df["Market Category"] = df["Market Category"].fillna("Unknown")
    df = df.dropna(subset=["Engine Fuel Type"])
    df["Engine Cylinders"] = df["Engine Cylinders"].astype("Int64")
    df = df.dropna(subset=["Number of Doors"])
    df = df.drop_duplicates()

    X = df.drop(columns=["MSRP"])
    Y = df["MSRP"]

    # 2. Stratified split (70% / 15% / 15%)
    Y_bins = pd.qcut(Y, q=10, labels=False, duplicates="drop")
    X_train, X_temp, Y_train, Y_temp, _, bins_temp = train_test_split(
        X, Y, Y_bins, test_size=0.3, random_state=42, stratify=Y_bins
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.5, random_state=50, stratify=bins_temp
    )

    hp_median = float(X_train["Engine HP"].median())
    cylinders_median = float(X_train["Engine Cylinders"].median())
<<<<<<< HEAD

=======
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    for split_df in (X_train, X_val, X_test):
        split_df["Engine HP"] = split_df["Engine HP"].fillna(hp_median)
        split_df["Engine Cylinders"] = split_df["Engine Cylinders"].fillna(cylinders_median).astype("Int64")

<<<<<<< HEAD
    # Keep readable test samples for GUI quick-fill
    test_readable = X_test.copy()
    test_readable["MSRP"] = Y_test.values

=======
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    # 3. Fit encoders on Train only
    low_cardinality = [
        "Transmission Type",
        "Driven_Wheels",
        "Vehicle Size",
        "Engine Fuel Type",
        "Vehicle Style",
    ]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(transform="pandas")
<<<<<<< HEAD
    X_train_ohe = ohe.fit_transform(X_train[low_cardinality])
    X_val_ohe = ohe.transform(X_val[low_cardinality])
    X_test_ohe = ohe.transform(X_test[low_cardinality])

    X_train_final = pd.concat([X_train.drop(columns=low_cardinality), X_train_ohe], axis=1)
    X_val_final = pd.concat([X_val.drop(columns=low_cardinality), X_val_ohe], axis=1)
    X_test_final = pd.concat([X_test.drop(columns=low_cardinality), X_test_ohe], axis=1)

    target_cols = ["Make", "Model"]
    target_enc = TargetEncoder(target_type="continuous").set_output(transform="pandas")
    Y_train_float = Y_train.astype(float)
    X_train_te = target_enc.fit_transform(X_train[target_cols], Y_train_float)
    X_val_te = target_enc.transform(X_val[target_cols])
    X_test_te = target_enc.transform(X_test[target_cols])

    X_train_final = pd.concat([X_train_final.drop(columns=target_cols), X_train_te], axis=1)
    X_val_final = pd.concat([X_val_final.drop(columns=target_cols), X_val_te], axis=1)
    X_test_final = pd.concat([X_test_final.drop(columns=target_cols), X_test_te], axis=1)

    mlb = MultiLabelBinarizer()
    split_market = lambda s: s.apply(lambda x: [i.strip() for i in x.split(",")])
    X_train_mkt = pd.DataFrame(
        mlb.fit_transform(split_market(X_train["Market Category"])),
        columns=mlb.classes_,
        index=X_train.index,
    )
    X_val_mkt = pd.DataFrame(
        mlb.transform(split_market(X_val["Market Category"])),
        columns=mlb.classes_,
        index=X_val.index,
    )
    X_test_mkt = pd.DataFrame(
        mlb.transform(split_market(X_test["Market Category"])),
        columns=mlb.classes_,
        index=X_test.index,
    )

    X_train_final = pd.concat([X_train_final.drop(columns=["Market Category"]), X_train_mkt], axis=1)
    X_val_final = pd.concat([X_val_final.drop(columns=["Market Category"]), X_val_mkt], axis=1)
    X_test_final = pd.concat([X_test_final.drop(columns=["Market Category"]), X_test_mkt], axis=1)

    feature_cols = list(X_train_final.columns)

=======
    X_train_final = pd.concat([X_train.drop(columns=low_cardinality), ohe.fit_transform(X_train[low_cardinality])], axis=1)
    X_val_final = pd.concat([X_val.drop(columns=low_cardinality), ohe.transform(X_val[low_cardinality])], axis=1)
    X_test_final = pd.concat([X_test.drop(columns=low_cardinality), ohe.transform(X_test[low_cardinality])], axis=1)

    target_cols = ["Make", "Model"]
    target_enc = TargetEncoder(target_type="continuous").set_output(transform="pandas")
    X_train_final = pd.concat(
        [X_train_final.drop(columns=target_cols), target_enc.fit_transform(X_train[target_cols], Y_train.astype(float))],
        axis=1,
    )
    X_val_final = pd.concat(
        [X_val_final.drop(columns=target_cols), target_enc.transform(X_val[target_cols])],
        axis=1,
    )
    X_test_final = pd.concat(
        [X_test_final.drop(columns=target_cols), target_enc.transform(X_test[target_cols])],
        axis=1,
    )

    mlb = MultiLabelBinarizer()
    split_market = lambda s: s.apply(lambda x: [i.strip() for i in x.split(",")])
    X_train_final = pd.concat(
        [
            X_train_final.drop(columns=["Market Category"]),
            pd.DataFrame(mlb.fit_transform(split_market(X_train["Market Category"])), columns=mlb.classes_, index=X_train.index),
        ],
        axis=1,
    )
    X_val_final = pd.concat(
        [
            X_val_final.drop(columns=["Market Category"]),
            pd.DataFrame(mlb.transform(split_market(X_val["Market Category"])), columns=mlb.classes_, index=X_val.index),
        ],
        axis=1,
    )
    X_test_final = pd.concat(
        [
            X_test_final.drop(columns=["Market Category"]),
            pd.DataFrame(mlb.transform(split_market(X_test["Market Category"])), columns=mlb.classes_, index=X_test.index),
        ],
        axis=1,
    )

    # 4. Apply encoded-stage MSRP <= 600,000 outlier filter (matches Cell 31 of preprocessing&cleaning.ipynb)
    train_mask = Y_train <= 600000
    val_mask = Y_val <= 600000
    test_mask = Y_test <= 600000

    X_train_final, Y_train = X_train_final[train_mask], Y_train[train_mask]
    X_val_final, Y_val = X_val_final[val_mask], Y_val[val_mask]
    X_test_final, Y_test = X_test_final[test_mask], Y_test[test_mask]

    test_readable = X_test[test_mask].copy()
    test_readable["MSRP"] = Y_test.values

    feature_cols = list(X_train_final.columns)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    X_train_np = X_train_final[feature_cols].to_numpy(dtype=float)
    y_train_np = Y_train.to_numpy(dtype=float)
    X_val_np = X_val_final[feature_cols].to_numpy(dtype=float)
    y_val_np = Y_val.to_numpy(dtype=float)
    X_test_np = X_test_final[feature_cols].to_numpy(dtype=float)
    y_test_np = Y_test.to_numpy(dtype=float)

<<<<<<< HEAD
    # 4. Train Linear Regression (Sklearn + MinMaxScaler)
=======
    # 5. Linear Regression (Sklearn + MinMaxScaler)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    lr_scaler = MinMaxScaler()
    lr_model = LinearRegression()
    lr_model.fit(lr_scaler.fit_transform(X_train_np), y_train_np)
    lr_val_pred = lr_model.predict(lr_scaler.transform(X_val_np))
    lr_test_pred = lr_model.predict(lr_scaler.transform(X_test_np))

<<<<<<< HEAD
    # 5. Train Linear Regression (NumPy from scratch, tune learning rate on Validation)
=======
    # 6. Linear Regression (NumPy from scratch, tune learning rate on Validation)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    best_lr, best_err = None, float("inf")
    for lr in [0.0001, 0.001, 0.01, 0.05, 0.1]:
        m = LinearRegressionNumPy(learning_rate=lr)
        m.fit(X_train_np, y_train_np)
        err = np.mean((m.predict(X_val_np) - y_val_np) ** 2)
        if err < best_err:
            best_err, best_lr = err, lr
    np_model = LinearRegressionNumPy(learning_rate=best_lr)
    np_model.fit(X_train_np, y_train_np)
    np_val_pred = np_model.predict(X_val_np)
    np_test_pred = np_model.predict(X_test_np)

<<<<<<< HEAD
    # 6. Train KNN Regressor (StandardScaler on numerical_features, tune odd k in 1..49 on Validation)
=======
    # 7. KNN Regressor (StandardScaler on numerical_features, tune odd k in 1..49)
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    knn_num_features = [
        "Year",
        "Engine HP",
        "Engine Cylinders",
        "Number of Doors",
        "highway MPG",
        "city mpg",
        "Popularity",
        "Make",
        "Model",
    ]
    knn_scaler = StandardScaler()
    X_train_knn = X_train_final[feature_cols].copy().astype(float)
    X_val_knn = X_val_final[feature_cols].copy().astype(float)
    X_test_knn = X_test_final[feature_cols].copy().astype(float)

    X_train_knn[knn_num_features] = knn_scaler.fit_transform(X_train_knn[knn_num_features])
    X_val_knn[knn_num_features] = knn_scaler.transform(X_val_knn[knn_num_features])
    X_test_knn[knn_num_features] = knn_scaler.transform(X_test_knn[knn_num_features])

    best_k, best_r2 = None, float("-inf")
    for k in range(1, 51, 2):
        m = KNeighborsRegressor(n_neighbors=k, weights="distance")
        m.fit(X_train_knn, y_train_np)
        r2 = r2_score(y_val_np, m.predict(X_val_knn))
        if r2 > best_r2:
            best_r2, best_k = r2, k

    knn_model = KNeighborsRegressor(n_neighbors=best_k, weights="distance")
    knn_model.fit(X_train_knn, y_train_np)
    knn_val_pred = knn_model.predict(X_val_knn)
    knn_test_pred = knn_model.predict(X_test_knn)

<<<<<<< HEAD
    # 7. Save artifacts
    preprocessing_bundle = {
        "low_cardinality": low_cardinality,
        "target_cols": target_cols,
        "ohe": ohe,
        "target_enc": target_enc,
        "mlb": mlb,
        "hp_median": hp_median,
        "cylinders_median": cylinders_median,
        "feature_cols": feature_cols,
        "knn_num_features": knn_num_features,
    }
    joblib.dump(preprocessing_bundle, out_dir / "preprocessing.joblib")

=======
    # 8. Save artifacts
    joblib.dump(
        {
            "low_cardinality": low_cardinality,
            "target_cols": target_cols,
            "ohe": ohe,
            "target_enc": target_enc,
            "mlb": mlb,
            "hp_median": hp_median,
            "cylinders_median": cylinders_median,
            "feature_cols": feature_cols,
            "knn_num_features": knn_num_features,
        },
        out_dir / "preprocessing.joblib",
    )
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
    joblib.dump({"scaler": lr_scaler, "model": lr_model}, out_dir / "linear_regression_sklearn.joblib")
    joblib.dump(
        {
            "learning_rate": best_lr,
            "weights": np_model.weights,
            "intercept": np_model.intercept,
            "x_min": np_model.x_min,
            "x_range": np_model.x_range,
            "y_min": np_model.y_min,
            "y_range": np_model.y_range,
        },
        out_dir / "linear_regression_numpy.joblib",
    )
    joblib.dump({"scaler": knn_scaler, "model": knn_model, "best_k": best_k}, out_dir / "knn_regressor.joblib")

<<<<<<< HEAD
    # Save UI metadata (dropdown choices, metrics, test actual vs predicted)
    make_models = (
        df.groupby("Make")["Model"]
=======
    df_filtered = df[df["MSRP"] <= 600000]
    make_models = (
        df_filtered.groupby("Make")["Model"]
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )
    metadata = {
<<<<<<< HEAD
        "makes": sorted(df["Make"].unique().tolist()),
        "make_models": make_models,
        "fuel_types": sorted(df["Engine Fuel Type"].unique().tolist()),
        "transmissions": sorted(df["Transmission Type"].unique().tolist()),
        "driven_wheels": sorted(df["Driven_Wheels"].unique().tolist()),
        "vehicle_sizes": sorted(df["Vehicle Size"].unique().tolist()),
        "vehicle_styles": sorted(df["Vehicle Style"].unique().tolist()),
        "market_categories": sorted(mlb.classes_.tolist()),
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "split_sizes": {"Train": len(X_train), "Validation": len(X_val), "Test": len(X_test)},
=======
        "makes": sorted(df_filtered["Make"].unique().tolist()),
        "make_models": make_models,
        "fuel_types": sorted(df_filtered["Engine Fuel Type"].unique().tolist()),
        "transmissions": sorted(df_filtered["Transmission Type"].unique().tolist()),
        "driven_wheels": sorted(df_filtered["Driven_Wheels"].unique().tolist()),
        "vehicle_sizes": sorted(df_filtered["Vehicle Size"].unique().tolist()),
        "vehicle_styles": sorted(df_filtered["Vehicle Style"].unique().tolist()),
        "market_categories": sorted(mlb.classes_.tolist()),
        "year_min": int(df_filtered["Year"].min()),
        "year_max": int(df_filtered["Year"].max()),
        "split_sizes": {"Train": len(X_train_final), "Validation": len(X_val_final), "Test": len(X_test_final)},
>>>>>>> 574dee8f6a0409a37cf571766e216d1502960132
        "metrics": {
            "Linear Regression (Sklearn)": {
                "Validation": compute_metrics(y_val_np, lr_val_pred),
                "Test": compute_metrics(y_test_np, lr_test_pred),
            },
            "Linear Regression (NumPy)": {
                "best_lr": best_lr,
                "Validation": compute_metrics(y_val_np, np_val_pred),
                "Test": compute_metrics(y_test_np, np_test_pred),
            },
            "KNN Regressor": {
                "best_k": best_k,
                "Validation": compute_metrics(y_val_np, knn_val_pred),
                "Test": compute_metrics(y_test_np, knn_test_pred),
            },
        },
        "test_plot_data": {
            "y_test": y_test_np,
            "Linear Regression (Sklearn)": lr_test_pred,
            "Linear Regression (NumPy)": np_test_pred,
            "KNN Regressor": knn_test_pred,
        },
        "sample_test_cars": test_readable.head(25).reset_index(drop=True),
    }
    joblib.dump(metadata, out_dir / "metadata.joblib")

    print("Saved Part A models & metadata to:", out_dir)
    for model_name, m in metadata["metrics"].items():
        print(f"  {model_name} -> Test R2: {m['Test']['R2']:.4f}, MAE: ${m['Test']['MAE']:,.2f}, RMSE: ${m['Test']['RMSE']:,.2f}")


if __name__ == "__main__":
    main()
