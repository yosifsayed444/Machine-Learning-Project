import numpy as np
from pathlib import Path
<<<<<<< Updated upstream
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_logistic_regression():
=======
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"
x=np.load(DATA_PATH/ "x.npy")
y=np.load(DATA_PATH/"y.npy")
split_data=np.load(DATA_PATH/"split_indices.npz")
# C_values = [0.01, 0.1, 1.0, 10.0, 100.0]
train=split_data["train"]
validation=split_data["validation"]
test=split_data["test"]
>>>>>>> Stashed changes

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")

    split_data = np.load(DATA_PATH / "split_indices.npz")

<<<<<<< Updated upstream
    train = split_data["train"]
    validation = split_data["validation"]
    test = split_data["test"]

    x_train, y_train = x[train], y[train]
    x_validation, y_validation = x[validation], y[validation]
    x_test, y_test = x[test], y[test]

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_validation = scaler.transform(x_validation)
    x_test = scaler.transform(x_test)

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

    y_test_pred = best_model.predict(x_test)
    test_accuracy = accuracy_score(y_test, y_test_pred) * 100

    print("\nTest Results")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=np.unique(y), zero_division=0))

    return test_accuracy
=======
logistic_model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    class_weight="balanced"
)

logistic_model.fit(x_train, y_train)

y_pred = logistic_model.predict(x_validation)

joblib.dump(logistic_model,BASE_DIR / "logistic_model.pkl")
print("Model location:", BASE_DIR / "logistic_model.pkl")
print("File exists:", (BASE_DIR / "logistic_model.pkl").exists())
print("Model saved successfully!")
>>>>>>> Stashed changes
