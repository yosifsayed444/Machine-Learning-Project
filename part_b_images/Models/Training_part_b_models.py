import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from Evaluation.knn_evaluating import evaluate_knn
from Evaluation.logistic_evaluating import evaluate_logistic
from Evaluation.kmeans_evaluating import evaluate_kmeans
from Models.KMeans.kmeans import predict_kmeans, run_kmeans
from Models.KNN.knn import predict_knn, run_knn
from Models.Logistic_Regression.logistic_regression import (
    predict_logistic,
    run_logistic_regression,
)
from Models.stacking_ensemble import train_ensemble
from Models.voting_ensemble import train_voting_ensemble

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT_DIR.parent
DATA_PATH = ROOT_DIR / "output" / "prepared"
OUTPUT_DIR = PROJECT_ROOT / "part_d_gui" / "saved_models" / "part_b"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

def load_data():
    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")
    split = np.load(DATA_PATH / "split_indices.npz")
    return x, y, split


def main():
    x, y, split = load_data()
    train_idx, test_idx = split["train"], split["test"]
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]
    labels = np.unique(y)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    print("Training KNN...")
    knn = run_knn()
    knn_prediction = predict_knn(knn, x_test)
    knn["test_accuracy"] = evaluate_knn(y_test, knn_prediction, labels, title="KNN") / 100
    joblib.dump(knn, OUTPUT_DIR / "knn.joblib")
    results["KNN"] = knn["test_accuracy"]

    print("\nTraining Logistic Regression...")
    logistic = run_logistic_regression()
    logistic_prediction = predict_logistic(logistic, x_test)
    logistic["test_accuracy"] = evaluate_logistic(y_test, logistic_prediction, labels) / 100
    joblib.dump(logistic, OUTPUT_DIR / "logistic_regression.joblib")
    results["Logistic Regression"] = logistic["test_accuracy"]

    print("\nTraining K-Means...")
    kmeans = run_kmeans()
    kmeans_prediction = predict_kmeans(kmeans, x_test)
    x_test_pca = kmeans["pca"].transform(kmeans["scaler"].transform(x_test))
    clusters = kmeans["model"].predict(x_test_pca)
    kmeans["test_accuracy"] = evaluate_kmeans(y_test,kmeans_prediction,clusters,x_test_pca,kmeans["best_k"],kmeans["best_accuracy"],) / 100
    joblib.dump(kmeans, OUTPUT_DIR / "kmeans.joblib")
    results["K-Means"] = kmeans["test_accuracy"]

    print("\nTraining Stacking Ensemble...")
    stacking = train_ensemble(x_train, y_train)
    stacking.test_accuracy = float(accuracy_score(y_test, stacking.predict(x_test)))
    print(f"Stacking Ensemble Test Accuracy: {stacking.test_accuracy:.2%}")
    joblib.dump(stacking, OUTPUT_DIR / "stacking_ensemble.joblib")
    results["Stacking Ensemble"] = stacking.test_accuracy

    print("\nTraining Voting Ensemble...")
    voting = train_voting_ensemble(x_train, y_train)
    voting.test_accuracy = float(accuracy_score(y_test, voting.predict(x_test)))
    print(f"Voting Ensemble Test Accuracy: {voting.test_accuracy:.2%}")
    joblib.dump(voting, OUTPUT_DIR / "voting_ensemble.joblib")
    results["Voting Ensemble"] = voting.test_accuracy

    print("\nFINAL TEST ACCURACY")
    for name, score in results.items():
        print(f"{name}: {score:.2%}")
    print(f"\nModels saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
