import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

def run_knn():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]

    y_train = y[train]
    y_validation = y[validation]

    scaler = StandardScaler()
    x_train = scaler.fit_transform(np.sqrt(np.maximum(x[train], 0)))
    x_validation = scaler.transform(np.sqrt(np.maximum(x[validation], 0)))

    components_list = [20, 30, 40, 50, 60, 70, 80, 90, 100]

    best_components = None
    best_k = None
    best_metric = None
    best_knn = None
    best_pca = None
    best_accuracy = 0

    for components in components_list:
        pca = PCA(n_components=components, whiten=True, random_state=42)

        x_train_pca = pca.fit_transform(x_train)
        x_validation_pca = pca.transform(x_validation)

        for metric in ["euclidean", "cosine"]:
            for k in range(1, 100):
                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    weights="distance",
                    metric=metric
                )
                knn.fit(x_train_pca, y_train)
                predictions = knn.predict(x_validation_pca)
                val_accuracy = accuracy_score(y_validation, predictions)

                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    best_components = components
                    best_k = k
                    best_metric = metric
                    best_knn = knn
                    best_pca = pca

    print("\nBest KNN Configuration")
    print(f"Components: {best_components} | K: {best_k} | Metric: {best_metric} | Validation Accuracy: {best_accuracy:.2%}")

    return {
        "model": best_knn,
        "scaler": scaler,
        "pca": best_pca,
        "best_components": best_components,
        "best_k": best_k,
        "best_metric": best_metric,
        "labels": np.unique(y),
    }


def predict_knn(result, x):
    x = np.sqrt(np.maximum(x, 0))
    x = result["scaler"].transform(x)
    x = result["pca"].transform(x)

    return result["model"].predict(x)