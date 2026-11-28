import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    accuracy_score,
    silhouette_score,
    confusion_matrix,
    classification_report
)


def run_kmeans():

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

    pca = PCA(n_components=20, random_state=42)
    x_train = pca.fit_transform(x_train)
    x_validation = pca.transform(x_validation)
    x_test = pca.transform(x_test)

    best_k = None
    best_accuracy = -1
    best_model = None
    best_mapping = None

    # Tuning
    for number_of_clusters in [3, 4, 5, 6, 7]:

        model = KMeans(
            n_clusters=number_of_clusters,
            n_init=20,
            random_state=42
        )
        model.fit(x_train)

        cluster_to_label = {}
        for cluster in range(number_of_clusters):
            cluster_labels = y_train[model.labels_ == cluster]

            if len(cluster_labels) > 0:
                labels, counts = np.unique(cluster_labels, return_counts=True)
                cluster_to_label[cluster] = labels[np.argmax(counts)]
            else:
                labels, counts = np.unique(y_train, return_counts=True)
                cluster_to_label[cluster] = labels[np.argmax(counts)]

        validation_clusters = model.predict(x_validation)
        validation_predictions = np.array([
            cluster_to_label[cluster] for cluster in validation_clusters
        ])
        validation_accuracy = accuracy_score(y_validation, validation_predictions)

        print(
            f"Clusters: {number_of_clusters} | "
            f"Validation Accuracy: {validation_accuracy:.2%}"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_k = number_of_clusters
            best_model = model
            best_mapping = cluster_to_label

    # Evaluating
    test_clusters = best_model.predict(x_test)
    y_test_pred = np.array([best_mapping[cluster] for cluster in test_clusters])

    test_accuracy = accuracy_score(y_test, y_test_pred) * 100
    test_silhouette = silhouette_score(x_test, test_clusters)

    print("\nBest K-Means Configuration")
    print(f"Number of Clusters: {best_k}")
    print(f"Validation Accuracy: {best_accuracy:.2%}")

    print("\nTest Results")
    print(f"Test Accuracy (cluster -> majority class): {test_accuracy:.2f}%")
    print(f"Silhouette Score: {test_silhouette:.4f}")
    print(f"Adjusted Rand Index: {adjusted_rand_score(y_test, test_clusters):.4f}")
    print(f"Normalized Mutual Information: {normalized_mutual_info_score(y_test, test_clusters):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=np.unique(y), zero_division=0))

    return test_accuracy
