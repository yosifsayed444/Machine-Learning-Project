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
    DATA_PATH = BASE_DIR.parent / "output" / "prepared"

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

    print_section("3. K-MEANS")
    results["K-Means"] = kmeans()

    print_section("FINAL MODEL COMPARISON")

    print(f"{'Model':<25}{'Without Ensemble':>18}{'With Ensemble':>18}")
    print("-" * 61)

    for name, (base_acc, ens_acc) in results.items():
        print(f"{name:<25}{base_acc:>15.2f} %{ens_acc:>15.2f} %")

    best_without = max(results.items(), key=lambda item: item[1][0])
    best_with = max(results.items(), key=lambda item: item[1][1])

    print("-" * 61)
    print(f"Best Without Ensemble : {best_without[0]} ({best_without[1][0]:.2f} %)")
    print(f"Best With Ensemble    : {best_with[0]} ({best_with[1][1]:.2f} %)")

if __name__ == "__main__":
    main()