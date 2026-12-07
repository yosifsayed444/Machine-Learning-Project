import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from Evaluation.kmeans_evaluating import evaluate_kmeans
from Evaluation.knn_evaluating import evaluate_knn
from Evaluation.logistic_evaluating import evaluate_logistic
from Models.KMeans.kmeans import predict_kmeans, run_kmeans
from Models.KNN.knn import predict_knn, run_knn
from Models.Logistic_Regression.logistic_regression import (
    predict_logistic,
    run_logistic_regression,
)
from Models.stacking_ensemble import train_ensemble
from Models.voting_ensemble import train_voting_ensemble

DATA_PATH = ROOT_DIR / "output" / "prepared"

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
        "Logistic Regression": evaluate_logistic(
            y_test, predict_logistic(logistic, x_test), labels
        ),
    }

    x_pca = kmeans["pca"].transform(kmeans["scaler"].transform(x_test))
    clusters = kmeans["model"].predict(x_pca)
    results["K-Means"] = evaluate_kmeans(
        y_test,
        predict_kmeans(kmeans, x_test),
        clusters,
        x_pca,
        kmeans["best_k"],
        kmeans["best_accuracy"],
    )

    print("\nTraining StackingClassifier...")
    stacking = train_ensemble(x_train, y_train)
    results["Stacking Ensemble"] = evaluate_logistic(
        y_test, stacking.predict(x_test), labels, title="Stacking Ensemble"
    )

    print("\nTraining VotingClassifier...")
    voting = train_voting_ensemble(x_train, y_train)
    results["Voting Ensemble"] = evaluate_logistic(
        y_test, voting.predict(x_test), labels, title="Voting Ensemble"
    )

    print("\nFINAL TEST ACCURACY")
    for name, score in results.items():
        print(f"{name}: {score:.2f}%")

if __name__ == "__main__":
    main()