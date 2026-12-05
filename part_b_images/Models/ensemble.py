import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

KNN_COMPONENTS = 80
KNN_K = 54
KNN_METRIC = "cosine"
LOGISTIC_C = 0.005


def sqrt_features(x):
    return np.sqrt(np.maximum(x, 0))


def train_ensemble(x_train, y_train):
    model = StackingClassifier(
        estimators=[
            ("knn", make_pipeline(
                FunctionTransformer(sqrt_features),
                StandardScaler(),
                PCA(n_components=KNN_COMPONENTS, whiten=True, random_state=42),
                KNeighborsClassifier(
                    n_neighbors=KNN_K, weights="distance", metric=KNN_METRIC
                ),
            )),
            ("logistic", make_pipeline(
                StandardScaler(),
                LogisticRegression(C=LOGISTIC_C, max_iter=3000),
            )),
        ],
        final_estimator=LogisticRegression(max_iter=3000),
        cv=5,
    )
    model.fit(x_train, y_train)
    return model
