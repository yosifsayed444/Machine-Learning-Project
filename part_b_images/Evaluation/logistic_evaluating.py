
import numpy as np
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

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR.parent / "output" / "prepared"
MODEL_PATH = BASE_DIR.parent / "Models" / "Logistic_Regression" / "logistic_model.pkl"

logistic_model = joblib.load(MODEL_PATH)

x = np.load(DATA_PATH / "x.npy")
y = np.load(DATA_PATH / "y.npy")

split_data = np.load(DATA_PATH / "split_indices.npz")
test = split_data["test"]

x_test = x[test]
y_test = y[test]

y_pred = logistic_model.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))