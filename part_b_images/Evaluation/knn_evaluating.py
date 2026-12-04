import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_knn(y_test, y_pred, labels, title="KNN"):
    accuracy = accuracy_score(y_test, y_pred) * 100
    print(f"\n{title} Test Results")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))
    return accuracy
