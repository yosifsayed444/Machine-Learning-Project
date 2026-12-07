import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

def run_knn():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]

    X_train_raw, y_train = x[train], y[train]
    X_val_raw, y_val = x[validation], y[validation]

    X_train = np.sqrt(np.maximum(X_train_raw, 0))
    X_val = np.sqrt(np.maximum(X_val_raw, 0))

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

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
                knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric=metric)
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
    x_scaled = result["scaler"].transform(x)
    x_pca = result["pca"].transform(x_scaled)
    return result["model"].predict(x_pca)
