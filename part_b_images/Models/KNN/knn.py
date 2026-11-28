<<<<<<< Updated upstream
import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

=======
import numpy as np 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from pathlib import Path
import joblib



BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"
x=np.load(DATA_PATH/ "x.npy")
y=np.load(DATA_PATH/"y.npy")
split_data=np.load(DATA_PATH/"split_indices.npz")
>>>>>>> Stashed changes

def run_knn():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"

    x = np.nan_to_num(np.load(DATA_PATH / "X.npy"))
    y = np.load(DATA_PATH / "y.npy")

<<<<<<< Updated upstream
    split_data = np.load(DATA_PATH / "split_indices.npz")

    train = split_data["train"]
    validation = split_data["validation"]
    test = split_data["test"]

    X_train, y_train = x[train], y[train]
    X_val, y_val = x[validation], y[validation]
    X_test, y_test = x[test], y[test]

    X_train = np.sqrt(np.maximum(X_train, 0))
    X_val = np.sqrt(np.maximum(X_val, 0))
    X_test = np.sqrt(np.maximum(X_test, 0))

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    components_list = [20, 30, 40, 50, 60, 70, 80, 90, 100]

    best_components = None
    best_k = None
    best_metric = None
    best_knn = None
    best_pca = None
    best_accuracy = 0

    for components in components_list:

        pca = PCA(n_components=components, whiten=True, random_state=42)
        X_train_pca = pca.fit_transform(X_train_s)
        X_val_pca = pca.transform(X_val_s)

        for metric in ["euclidean", "cosine"]:
            for k in range(1, 100):

                knn = KNeighborsClassifier(
                    n_neighbors=k,
                    weights="distance",
                    metric=metric
                )
                knn.fit(X_train_pca, y_train)

                val_accuracy = accuracy_score(y_val, knn.predict(X_val_pca))

                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    best_components = components
                    best_k = k
                    best_metric = metric
                    best_knn = knn
                    best_pca = pca

    print("\nBest KNN Configuration")
    print(
        f"Components: {best_components} | K: {best_k} | "
        f"Metric: {best_metric} | Validation Accuracy: {best_accuracy:.2%}"
    )

    X_test_pca = best_pca.transform(X_test_s)
    y_test_pred = best_knn.predict(X_test_pca)
    test_accuracy = accuracy_score(y_test, y_test_pred) * 100

    print("\nTest Results")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred, labels=np.unique(y)))
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=np.unique(y), zero_division=0))

    return test_accuracy
=======
x_test=x[split_data["test"]]
y_test=y[split_data["test"]]
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_validation_scaled = scaler.transform(x_validation)
x_test_scaled = scaler.transform(x_test)


knn_model=KNeighborsClassifier(n_neighbors=10,weights="distance")

knn_model.fit(x_train_scaled,y_train)


joblib.dump(scaler, BASE_DIR / "scaler.pkl")
joblib.dump(knn_model, BASE_DIR / "knn_model.pkl")
>>>>>>> Stashed changes
