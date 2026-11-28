
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR.parent / "Models" / "KNN"

MODEL_PATH = MODEL_DIR / "knn_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

DATA_PATH = BASE_DIR.parent / "output" / "prepared"

knn_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

x = np.load(DATA_PATH / "x.npy")
y = np.load(DATA_PATH / "y.npy")

split_data = np.load(DATA_PATH / "split_indices.npz")

test = split_data["test"]

x_test = x[test]
y_test = y[test]

x_test_scaled = scaler.transform(x_test)

y_pred = knn_model.predict(x_test_scaled)

print(f"Accuracy of the model: {accuracy_score(y_test, y_pred)}")


