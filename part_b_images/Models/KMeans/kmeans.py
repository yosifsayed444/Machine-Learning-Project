import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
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
from sklearn.metrics import accuracy_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from Evaluation.kmeans_evaluating import evaluate_kmeans

def _augment_with_cluster_distances(x_features, x_pca, kmeans_model):
    distances = kmeans_model.transform(x_pca)
    return np.hstack([x_features, distances])

<<<<<<< Updated upstream
def run_kmeans():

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

    # 1. Unsupervised K-Means tuning on 20-D PCA space
    scaler_20 = StandardScaler()
    x_train_20 = scaler_20.fit_transform(x_train_raw)
    x_validation_20 = scaler_20.transform(x_validation_raw)
    x_test_20 = scaler_20.transform(x_test_raw)

    pca_20 = PCA(n_components=20, random_state=42)
    x_train_pca20 = pca_20.fit_transform(x_train_20)
    x_validation_pca20 = pca_20.transform(x_validation_20)
    x_test_pca20 = pca_20.transform(x_test_20)

    best_k = None
    best_accuracy = -1
    best_kmeans = None
    best_mapping = None

    for number_of_clusters in [3, 4, 5, 6, 7]:

        model = KMeans(
            n_clusters=number_of_clusters,
            n_init=20,
            random_state=42
        )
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
            best_kmeans = model
            best_mapping = cluster_to_label

    test_clusters = best_kmeans.predict(x_test_pca20)
    y_test_kmeans_pred = np.array([best_mapping[cluster] for cluster in test_clusters])

    kmeans_test_accuracy = evaluate_kmeans( y_test, y_test_kmeans_pred, test_clusters, x_test_pca20, best_k, best_accuracy)

    # 2. Supervised Ensemble augmented with K-Means centroid distances
    x_train_aug = _augment_with_cluster_distances(x_train_raw, x_train_pca20, best_kmeans)
    x_validation_aug = _augment_with_cluster_distances(x_validation_raw, x_validation_pca20, best_kmeans)
    x_test_aug = _augment_with_cluster_distances(x_test_raw, x_test_pca20, best_kmeans)

=======
def _build_ensemble_estimators():
>>>>>>> Stashed changes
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
        ("et", et_clf),
        ("rf", rf_clf),
        ("hgb", hgb_pipe),
        ("svm", svm_pipe),
        ("mlp", mlp_pipe),
    ]

def run_kmeans():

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

    # 1. Unsupervised K-Means tuning on 20-D PCA space (Without Ensemble)
    scaler_20 = StandardScaler()
    x_train_20 = scaler_20.fit_transform(x_train_raw)
    x_validation_20 = scaler_20.transform(x_validation_raw)
    x_test_20 = scaler_20.transform(x_test_raw)

    pca_20 = PCA(n_components=20, random_state=42)
    x_train_pca20 = pca_20.fit_transform(x_train_20)
    x_validation_pca20 = pca_20.transform(x_validation_20)
    x_test_pca20 = pca_20.transform(x_test_20)

    best_k = None
    best_accuracy = -1
    best_kmeans = None
    best_mapping = None

    for number_of_clusters in [3, 4, 5, 6, 7]:

        model = KMeans(
            n_clusters=number_of_clusters,
            n_init=20,
            random_state=42
        )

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
            best_kmeans = model
            best_mapping = cluster_to_label

    test_clusters = best_kmeans.predict(x_test_pca20)
    y_test_kmeans_pred = np.array([best_mapping[cluster] for cluster in test_clusters])

    kmeans_test_accuracy = accuracy_score(y_test, y_test_kmeans_pred) * 100
    test_silhouette = silhouette_score(x_test_pca20, test_clusters)

    print("\nBest K-Means Configuration")
    print(f"Number of Clusters: {best_k}")
    print(f"Validation Accuracy: {best_accuracy:.2%}")

    print("\nTest Results (Without Ensemble)")
    print(f"Test Accuracy (cluster -> majority class): {kmeans_test_accuracy:.2f}%")
    print(f"Silhouette Score: {test_silhouette:.4f}")
    print(f"Adjusted Rand Index: {adjusted_rand_score(y_test, test_clusters):.4f}")
    print(f"Normalized Mutual Information: {normalized_mutual_info_score(y_test, test_clusters):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_kmeans_pred, labels=np.unique(y_test)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_kmeans_pred, labels=np.unique(y_test), zero_division=0))

    # 2. Supervised Ensemble augmented with K-Means centroid distances (With Ensemble)
    x_train_aug = _augment_with_cluster_distances(x_train_raw, x_train_pca20, best_kmeans)
    x_validation_aug = _augment_with_cluster_distances(x_validation_raw, x_validation_pca20, best_kmeans)
    x_test_aug = _augment_with_cluster_distances(x_test_raw, x_test_pca20, best_kmeans)

    estimators = _build_ensemble_estimators()

    best_weights = None
    best_ensemble_val_acc = -1.0
    best_ensemble_model = None

    weight_candidates = [
        [2, 1, 2, 3, 2],
        [1, 1, 2, 3, 2],
        [2, 1, 1, 2, 1],
    ]

    for weights in weight_candidates:
        model = VotingClassifier(
            estimators=estimators,
            voting="soft",
            weights=weights,
            n_jobs=-1,
        )
        
        model.fit(x_train_aug, y_train)

        val_acc = accuracy_score(y_validation, model.predict(x_validation_aug))

        if val_acc > best_ensemble_val_acc:
            best_ensemble_val_acc = val_acc
            best_weights = weights
            best_ensemble_model = model

    print("\nBest K-Means Ensemble Configuration")
    print(f"Weights: {best_weights} | Validation Accuracy: {best_ensemble_val_acc:.2%}")

    y_ens_pred = best_ensemble_model.predict(x_test_aug)
    ensemble_test_accuracy = accuracy_score(y_test, y_ens_pred) * 100

<<<<<<< Updated upstream
    evaluate_kmeans(y_test, y_test_pred, test_clusters, x_test_pca20, best_k, best_accuracy, ensemble=True)
    return test_accuracy
=======
    print("\nTest Results (With Ensemble)")
    print(f"Test Accuracy: {ensemble_test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_ens_pred, labels=np.unique(y_test)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_ens_pred, labels=np.unique(y_test), zero_division=0))

    return kmeans_test_accuracy, ensemble_test_accuracy
>>>>>>> Stashed changes
