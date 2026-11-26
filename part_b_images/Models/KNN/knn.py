import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report


def run_knn():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.load(DATA_PATH / "X.npy")
    y = np.load(DATA_PATH / "y.npy")

    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]
    test = split_data["test"]

    X_train, y_train = x[train], y[train]
    X_val, y_val = x[validation], y[validation]
    X_test, y_test = x[test], y[test]

    X_train = np.sqrt(X_train)
    X_val = np.sqrt(X_val)
    X_test = np.sqrt(X_test)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    pca = PCA(n_components=30, whiten=True, random_state=42)
    X_train_s = pca.fit_transform(X_train_s)
    X_val_s = pca.transform(X_val_s)
    X_test_s = pca.transform(X_test_s)

    best_k, best_metric, best_knn, best_knn_val = None, None, None, 0

    for m in ["euclidean", "cosine"]:
        for k in range(1, 50):

            knn = KNeighborsClassifier(
                n_neighbors=k,
                weights="distance",
                metric=m
            )

            knn.fit(X_train_s, y_train)

            val_acc = accuracy_score(y_val, knn.predict(X_val_s))

            if val_acc > best_knn_val:
                best_knn_val = val_acc
                best_k = k
                best_metric = m
                best_knn = knn

    print(f"Best KNN: k={best_k}, metric={best_metric}, Val Accuracy={best_knn_val:.4f}")

    y_test_pred = best_knn.predict(X_test_s)

    test_accuracy = accuracy_score(y_test, y_test_pred) * 100

    print(f"Test Accuracy={test_accuracy / 100:.4f}")

    print("\nClassification Report (validation):")
    print(classification_report(y_val, best_knn.predict(X_val_s)))

    return test_accuracy