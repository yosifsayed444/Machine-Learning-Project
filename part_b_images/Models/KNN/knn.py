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

    components_list = [20, 30, 40, 50, 60, 70 , 80, 90, 100]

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

        current_best = 0
        current_k = None
        current_metric = None
        current_knn = None

        for m in ["euclidean", "cosine"]:
            for k in range(1, 100):

                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    weights="distance",
                    metric=m
                )

                knn.fit(X_train_pca, y_train)

                val_acc = accuracy_score(y_val, knn.predict(X_val_pca))

                if val_acc > current_best:
                    current_best = val_acc
                    current_k = k
                    current_metric = m
                    current_knn = knn

        if current_best > best_accuracy:
            best_accuracy = current_best
            best_components = components
            best_k = current_k
            best_metric = current_metric
            best_knn = current_knn
            best_pca = pca

    print("\nBest KNN Configuration")
    print(
        f"Components: {best_components} | "
        f"K: {best_k} | "
        f"Metric: {best_metric} | "
        f"Validation Accuracy: {best_accuracy:.2%}"
    )

    X_test_pca = best_pca.transform(X_test_s)

    y_test_pred = best_knn.predict(X_test_pca)

    test_accuracy = accuracy_score(y_test, y_test_pred) * 100


    print("\nValidation Classification Report:")
    X_val_pca = best_pca.transform(X_val_s)
    print(classification_report(y_val, best_knn.predict(X_val_pca)))
    
    print(f"Test Accuracy: {test_accuracy:.2f}%")

    return test_accuracy