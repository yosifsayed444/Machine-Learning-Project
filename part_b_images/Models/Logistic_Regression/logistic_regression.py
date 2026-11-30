import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
<<<<<<< Updated upstream
from sklearn.metrics import accuracy_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Evaluation.logistic_evaluating import evaluate_logistic
=======
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)

from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
>>>>>>> Stashed changes

def _build_ensemble_estimators(lr_pipe):
    et_clf = ExtraTreesClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )

    rf_clf = RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )

    hgb_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=42,
        ),
    )

    svm_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        CalibratedClassifierCV(
            SVC(C=3.0, kernel="rbf", gamma="scale", random_state=42),
            cv=3,
            ensemble=False,
        ),
    )

    mlp_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-2,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
    )

    return [
        ("lr", lr_pipe),
        ("et", et_clf),
        ("rf", rf_clf),
        ("hgb", hgb_pipe),
        ("svm", svm_pipe),
        ("mlp", mlp_pipe),
    ]

def run_logistic_regression():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "Output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")

    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]
    test = split_data["test"]

    x_train_raw, y_train = x[train], y[train]
    x_validation_raw, y_validation = x[validation], y[validation]
    x_test_raw, y_test = x[test], y[test]

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw)
    x_validation = scaler.transform(x_validation_raw)
    x_test = scaler.transform(x_test_raw)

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
    base_test_accuracy = accuracy_score(y_test, y_test_pred) * 100

<<<<<<< Updated upstream
    evaluate_logistic(y_test, y_test_pred, np.unique(y))
    return test_accuracy
=======
    print("\nTest Results (Without Ensemble)")
    print(f"Test Accuracy: {base_test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=np.unique(y), zero_division=0))

    # Ensemble including the tuned Logistic Regression pipeline
    lr_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=best_c, max_iter=3000),
    )

    estimators = _build_ensemble_estimators(lr_pipe)

    best_weights = None
    best_ens_val_acc = -1.0
    best_ensemble = None

    for weights in [[2, 2, 1, 2, 3, 2], [3, 1, 1, 2, 3, 2], [1, 2, 1, 2, 3, 2]]:
        ens = VotingClassifier(
            estimators=estimators,
            voting="soft",
            weights=weights,
            n_jobs=-1,
        )
        
        ens.fit(x_train_raw, y_train)
        val_acc = accuracy_score(y_validation, ens.predict(x_validation_raw))

        if val_acc > best_ens_val_acc:
            best_ens_val_acc = val_acc
            best_weights = weights
            best_ensemble = ens

    print("\nBest Logistic Regression Ensemble Configuration")
    print(f"Weights: {best_weights} | Validation Accuracy: {best_ens_val_acc:.2%}")

    y_ens_pred = best_ensemble.predict(x_test_raw)
    ensemble_test_accuracy = accuracy_score(y_test, y_ens_pred) * 100

    print("\nTest Results (With Ensemble)")
    print(f"Test Accuracy: {ensemble_test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_ens_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_ens_pred, labels=np.unique(y), zero_division=0))

    return base_test_accuracy, ensemble_test_accuracy
>>>>>>> Stashed changes
