import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score
from Models.KNN.knn import run_knn, predict_knn
from Models.Logistic_Regression.logistic_regression import (
    run_logistic_regression,
    predict_logistic,
)
from Models.KMeans.kmeans import run_kmeans, predict_kmeans
from Models.ensemble import train_ensemble
from Evaluation.knn_evaluating import evaluate_knn
from Evaluation.logistic_evaluating import evaluate_logistic
from Evaluation.kmeans_evaluating import evaluate_kmeans

DATA_PATH = Path(__file__).resolve().parent.parent / "output" / "prepared"


def load_data():
    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split = np.load(DATA_PATH / "split_indices.npz")
    return x, y, split


def main():
    x, y, split = load_data()
    train, test = split["train"], split["test"]
    x_train, y_train = x[train], y[train]
    x_test, y_test = x[test], y[test]
    labels = np.unique(y)

    knn = run_knn()
    logistic = run_logistic_regression()
    kmeans = run_kmeans()

    results = {
        "KNN": evaluate_knn(y_test, predict_knn(knn, x_test), labels),
        "Logistic Regression": evaluate_logistic(y_test, predict_logistic(logistic, x_test), labels),
    }

    x_pca = kmeans["pca"].transform(kmeans["scaler"].transform(x_test))
    clusters = kmeans["model"].predict(x_pca)
    results["K-Means"] = evaluate_kmeans(y_test,predict_kmeans(kmeans, x_test),clusters,x_pca,kmeans["best_k"],kmeans["best_accuracy"],)


    print("\nTraining StackingClassifier...")
    stacking = train_ensemble(x_train, y_train)
    results["Stacking Ensemble"] = evaluate_logistic(y_test, stacking.predict(x_test), labels, title="Stacking Ensemble")

    print("\nFINAL TEST ACCURACY")
    for name, score in results.items():
        print(f"{name}: {score:.2f}%")


if __name__ == "__main__":
    main()
