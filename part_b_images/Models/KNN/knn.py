import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
<<<<<<< Updated upstream
from sklearn.metrics import accuracy_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Evaluation.knn_evaluating import evaluate_knn
=======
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

def _build_ensemble_estimators(knn_pipe):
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
        ("knn", knn_pipe),
        ("et", et_clf),
        ("rf", rf_clf),
        ("hgb", hgb_pipe),
        ("svm", svm_pipe),
        ("mlp", mlp_pipe),
    ]

def run_knn():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "Output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")

    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]
    test = split_data["test"]

    X_train_raw, y_train = x[train], y[train]
    X_val_raw, y_val = x[validation], y[validation]
    X_test_raw, y_test = x[test], y[test]

    X_train = np.sqrt(np.maximum(X_train_raw, 0))
    X_val = np.sqrt(np.maximum(X_val_raw, 0))
    X_test = np.sqrt(np.maximum(X_test_raw, 0))

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    components_list = [20, 30, 40, 50, 60, 70, 80, 90, 100]

    best_components = None
    best_k = None
    best_metric = None
    best_knn = None
    best_pca = None
    best_accuracy = 0

    for components in components_list:

        pca = PCA(n_components=components, whiten=True, random_state=42)
        X_train_pca = pca.fit_transform(X_train_s)
        X_val_pca = pca.transform(X_val_s)

        for metric in ["euclidean", "cosine"]:
            for k in range(1, 100):

                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    weights="distance",
                    metric=metric
                )

                knn.fit(X_train_pca, y_train)

                val_accuracy = accuracy_score(y_val, knn.predict(X_val_pca))

                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    best_components = components
                    best_k = k
                    best_metric = metric
                    best_knn = knn
                    best_pca = pca

    print("\nBest KNN Configuration")
    print(
        f"Components: {best_components} | K: {best_k} | "
        f"Metric: {best_metric} | Validation Accuracy: {best_accuracy:.2%}"
    )

    X_test_pca = best_pca.transform(X_test_s)
    y_test_pred = best_knn.predict(X_test_pca)
    base_test_accuracy = accuracy_score(y_test, y_test_pred) * 100

<<<<<<< Updated upstream
    evaluate_knn(y_test, y_test_pred, np.unique(y))
    return test_accuracy
=======
    print("\nTest Results (Without Ensemble)")
    print(f"Test Accuracy: {base_test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=np.unique(y), zero_division=0))

    # Ensemble including the tuned KNN pipeline
    knn_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=best_components, whiten=True, random_state=42),
        KNeighborsClassifier(
            n_neighbors=best_k,
            weights="distance",
            metric=best_metric,
        ),
    )
    
    estimators = _build_ensemble_estimators(knn_pipe)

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
        
        ens.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, ens.predict(X_val))

        if val_acc > best_ens_val_acc:
            best_ens_val_acc = val_acc
            best_weights = weights
            best_ensemble = ens

    print("\nBest KNN Ensemble Configuration")
    print(f"Weights: {best_weights} | Validation Accuracy: {best_ens_val_acc:.2%}")

    y_ens_pred = best_ensemble.predict(X_test)
    ensemble_test_accuracy = accuracy_score(y_test, y_ens_pred) * 100

    print("\nTest Results (With Ensemble)")
    print(f"Test Accuracy: {ensemble_test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_ens_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_ens_pred, labels=np.unique(y), zero_division=0))

    return base_test_accuracy, ensemble_test_accuracy
>>>>>>> Stashed changes
