import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, accuracy_score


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

    k_mean_model = KMeans(n_clusters=5, n_init=20, random_state=42)
    k_mean_model.fit(x_train)

    cluster_to_label = {}

    train_clusters = k_mean_model.labels_

    for cluster in range(5):
        labels, counts = np.unique(
            y_train[train_clusters == cluster],
            return_counts=True
        )

        cluster_to_label[cluster] = labels[np.argmax(counts)]

    def evaluate(name, x_part, y_part):

        clusters = k_mean_model.predict(x_part)

        y_pred = np.array([cluster_to_label[c] for c in clusters])

        print(name)
        print("Adjusted Rand Index:", round(adjusted_rand_score(y_part, clusters), 4))
        print("Normalized Mutual Information:", round(normalized_mutual_info_score(y_part, clusters), 4))
        print("Accuracy (cluster -> majority class):", round(accuracy_score(y_part, y_pred) * 100, 2), "%")

        return accuracy_score(y_part, y_pred) * 100

    print("K-Means Results")
    print("Inertia:", k_mean_model.inertia_)

    evaluate("\nValidation", x_validation, y_validation)

    test_accuracy = evaluate("\nTest", x_test, y_test)

    return test_accuracy