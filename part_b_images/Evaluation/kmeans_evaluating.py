import numpy as np
from sklearn.metrics import (accuracy_score, silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score, confusion_matrix,
                             classification_report)


def evaluate_kmeans(y_test, y_pred, clusters, x_pca, best_k, best_accuracy):
    accuracy = accuracy_score(y_test, y_pred) * 100
    print("\nK-Means Clustering Evaluation")
    print(f"Number of Clusters: {best_k}")
    print(f"Validation Accuracy: {best_accuracy:.2%}")
    print(f"Test Accuracy (cluster -> majority class): {accuracy:.2f}%")
    print(f"Silhouette Score: {silhouette_score(x_pca, clusters):.4f}")
    print(f"Adjusted Rand Index: {adjusted_rand_score(y_test, clusters):.4f}")
    print(f"Normalized Mutual Information: {normalized_mutual_info_score(y_test, clusters):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=np.unique(y_test)))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=np.unique(y_test), zero_division=0))
    return accuracy


def evaluate_kmeans_ensemble(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred) * 100
    print("\nK-Means Ensemble Test Results")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=np.unique(y_test)))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=np.unique(y_test), zero_division=0))
    return accuracy
