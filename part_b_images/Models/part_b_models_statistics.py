import numpy as np
from pathlib import Path

from KNN.knn import run_knn as knn
from Logistic_Regression.logistic_regression import run_logistic_regression as logistic
from KMeans.kmeans import run_kmeans as kmeans

def print_section(title):
    print("\n" + "=" * 72)
    print(title.center(72))
    print("=" * 72)

def main():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent / "Output" / "prepared"

    split_data = np.load(DATA_PATH / "split_indices.npz")

    print_section("PART B - MODEL EVALUATION")

    print("Dataset Split Information")
    print("-" * 72)
    print(f"Training Samples   : {len(split_data['train'])}")
    print(f"Validation Samples : {len(split_data['validation'])}")
    print(f"Testing Samples    : {len(split_data['test'])}")

    results = {}

    print_section("1. KNN")
    results["KNN"] = knn()

    print_section("2. LOGISTIC REGRESSION")
    results["Logistic Regression"] = logistic()

    print_section("3. K-MEANS + ENSEMBLE")
    results["K-Means + Ensemble"] = kmeans()

    print_section("FINAL MODEL COMPARISON")

    print(f"{'Model':<25}{'Test Accuracy':>18}")
    print("-" * 43)

    for name, accuracy in results.items():
        print(f"{name:<25}{accuracy:>16.2f} %")

    best_model = max(results, key=results.get)

    print("-" * 43)
    print(f"Best Model: {best_model}")
    print(f"Best Test Accuracy: {results[best_model]:.2f} %")

if __name__ == "__main__":
    main()