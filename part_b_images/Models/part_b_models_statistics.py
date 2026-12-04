import numpy as np
from pathlib import Path
from Models.KNN.knn import run_knn
from Models.Logistic_Regression.logistic_regression import run_logistic_regression
from Models.KMeans.kmeans import run_kmeans, _augment_with_cluster_distances
from Evaluation.knn_evaluating import evaluate_knn
from Evaluation.logistic_evaluating import evaluate_logistic
from Evaluation.kmeans_evaluating import evaluate_kmeans, evaluate_kmeans_ensemble


def section(title):
    print("\n" + "=" * 72)
    print(title.center(72))
    print("=" * 72)


def main():
    data_path = Path(__file__).resolve().parent.parent / "Output" / "prepared"
    x = np.nan_to_num(np.load(data_path / "X.npy"))
    y = np.load(data_path / "y.npy")
    split = np.load(data_path / "split_indices.npz")

    train, validation, test = split["train"], split["validation"], split["test"]
    x_test, y_test = x[test], y[test]
    labels = np.unique(y)

    section("PART B - MODEL STATISTICS")
    print(f"Training Samples: {len(train)} | Validation Samples: {len(validation)} | Testing Samples: {len(test)}")
    results = {}

    section("1. KNN")
    model = run_knn()
    x_knn = np.sqrt(np.maximum(x_test, 0))
    x_pca = model["pca"].transform(model["scaler"].transform(x_knn))
    results["KNN"] = (
        evaluate_knn(y_test, model["model"].predict(x_pca), labels, "KNN - Without Ensemble"),
        evaluate_knn(y_test, model["ensemble"].predict(x_knn), labels, "KNN - With Ensemble"),
    )

    section("2. LOGISTIC REGRESSION")
    model = run_logistic_regression()
    x_scaled = model["scaler"].transform(x_test)
    results["Logistic Regression"] = (
        evaluate_logistic(y_test, model["model"].predict(x_scaled), labels, "Logistic Regression - Without Ensemble"),
        evaluate_logistic(y_test, model["ensemble"].predict(x_test), labels, "Logistic Regression - With Ensemble"),
    )

    section("3. K-MEANS")
    model = run_kmeans()
    x_pca = model["pca"].transform(model["scaler"].transform(x_test))
    clusters = model["model"].predict(x_pca)
    predictions = np.array([model["mapping"][cluster] for cluster in clusters])
    base_accuracy = evaluate_kmeans(
        y_test, predictions, clusters, x_pca, model["best_k"], model["best_accuracy"]
    )
    x_augmented = _augment_with_cluster_distances(x_test, x_pca, model["model"])
    ensemble_accuracy = evaluate_kmeans_ensemble(y_test, model["ensemble"].predict(x_augmented))
    results["K-Means"] = (base_accuracy, ensemble_accuracy)

    section("FINAL MODEL COMPARISON")
    print(f"{'Model':<25}{'Without Ensemble':>18}{'With Ensemble':>18}")
    print("-" * 61)
    for name, (base, ensemble) in results.items():
        print(f"{name:<25}{base:>15.2f} %{ensemble:>15.2f} %")

    best_base = max(results.items(), key=lambda item: item[1][0])
    best_ensemble = max(results.items(), key=lambda item: item[1][1])
    print("-" * 61)
    print(f"Best Without Ensemble: {best_base[0]} ({best_base[1][0]:.2f}%)")
    print(f"Best With Ensemble: {best_ensemble[0]} ({best_ensemble[1][1]:.2f}%)")


if __name__ == "__main__":
    main()
