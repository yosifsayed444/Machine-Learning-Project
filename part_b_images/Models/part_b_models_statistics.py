from KNN.knn import run_knn as knn
from Logistic_Regression.logistic_regression import run_logistic_regression as logistic
from KMeans.kmeans import run_kmeans as kmeans

results = {}

results["KNN"] = knn()
results["Logistic Regression"] = logistic()
results["K-Means"] = kmeans()

print("=" * 20, "Comparison (test accuracy)", "=" * 20)

for name, acc in results.items():
    print(f"{name:22} {acc:.2f} %")

best = max(results, key=results.get)

print("\nBest model:", best)