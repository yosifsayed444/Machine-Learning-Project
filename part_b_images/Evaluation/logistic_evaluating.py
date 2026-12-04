from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_logistic(y_test, y_pred, labels, title="Logistic Regression"):
    accuracy = accuracy_score(y_test, y_pred) * 100
    print(f"\n{title} Test Results")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))
    return accuracy
