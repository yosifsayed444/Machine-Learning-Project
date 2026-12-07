import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score

def run_kmeans():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]

    x_train_raw, y_train = x[train], y[train]
    x_validation_raw, y_validation = x[validation], y[validation]

    scaler_20 = StandardScaler()
    x_train_20 = scaler_20.fit_transform(x_train_raw)
    x_validation_20 = scaler_20.transform(x_validation_raw)

    pca_20 = PCA(n_components=20, random_state=42)
    x_train_pca20 = pca_20.fit_transform(x_train_20)
    x_validation_pca20 = pca_20.transform(x_validation_20)

    best_k = None
    best_accuracy = -1
    best_kmeans = None
    best_mapping = None

    for number_of_clusters in [3, 4, 5, 6, 7]:
        model = KMeans(n_clusters=number_of_clusters, n_init=20, random_state=42)
        model.fit(x_train_pca20)

        cluster_to_label = {}
        for cluster in range(number_of_clusters):
            cluster_labels = y_train[model.labels_ == cluster]
            if len(cluster_labels) > 0:
                labels, counts = np.unique(cluster_labels, return_counts=True)
                cluster_to_label[cluster] = labels[np.argmax(counts)]
            else:
                labels, counts = np.unique(y_train, return_counts=True)
                cluster_to_label[cluster] = labels[np.argmax(counts)]

        validation_clusters = model.predict(x_validation_pca20)
        validation_predictions = np.array([cluster_to_label[cluster] for cluster in validation_clusters])
        validation_accuracy = accuracy_score(y_validation, validation_predictions)

        print(f"Clusters: {number_of_clusters} | Validation Accuracy: {validation_accuracy:.2%}")

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_k = number_of_clusters
            best_kmeans = model
            best_mapping = cluster_to_label

    print("\\nBest K-Means Configuration")
    print(f"Number of Clusters: {best_k} | Validation Accuracy: {best_accuracy:.2%}")

    return {
        "model": best_kmeans,
        "mapping": best_mapping,
        "scaler": scaler_20,
        "pca": pca_20,
        "best_k": best_k,
        "best_accuracy": best_accuracy,
    }


def predict_kmeans(result, x):
    x_scaled = result["scaler"].transform(x)
    x_pca = result["pca"].transform(x_scaled)
    clusters = result["model"].predict(x_pca)
    return np.array([result["mapping"][cluster] for cluster in clusters])
