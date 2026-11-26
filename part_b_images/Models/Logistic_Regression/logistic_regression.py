import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


def run_logistic_regression():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")

    split_data = np.load(DATA_PATH / "split_indices.npz")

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

    for c in [0.01, 0.03, 0.1, 0.3, 1, 3, 10]:

        model = LogisticRegression(C=c, max_iter=3000)
        model.fit(x_train, y_train)

        accuracy = accuracy_score(y_validation, model.predict(x_validation))

        print("C =", c, "| Validation Accuracy =", round(accuracy * 100, 2), "%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_c = c
            best_model = model

    print("\nLogistic Regression Validation Results")
    print("Best C:", best_c)
    print("Validation Accuracy:", round(best_accuracy * 100, 2), "%")

    print(classification_report(y_validation, best_model.predict(x_validation)))

    y_test_pred = best_model.predict(x_test)

    test_accuracy = accuracy_score(y_test, y_test_pred) * 100

    print("Test Accuracy:", round(test_accuracy, 2), "%")

    return test_accuracy