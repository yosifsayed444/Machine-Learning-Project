import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

def run_logistic_regression():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]

    x_train_raw, y_train = x[train], y[train]
    x_validation_raw, y_validation = x[validation], y[validation]

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw)
    x_validation = scaler.transform(x_validation_raw)

    best_c = None
    best_accuracy = 0
    best_model = None

    for c in [0.001, 0.005, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]:
        model = LogisticRegression(C=c, max_iter=3000)
        model.fit(x_train, y_train)
        accuracy = accuracy_score(y_validation, model.predict(x_validation))

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_c = c
            best_model = model

    print("\nBest Logistic Regression Configuration")
    print(f"C: {best_c} | Validation Accuracy: {best_accuracy:.2%}")

    return {
        "model": best_model,
        "scaler": scaler,
        "best_c": best_c,
        "labels": np.unique(y),
    }


def predict_logistic(result, x):
    x_scaled = result["scaler"].transform(x)
    return result["model"].predict(x_scaled)
