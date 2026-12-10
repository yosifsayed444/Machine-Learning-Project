import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

KNN_COMPONENTS = 80
KNN_K = 54
KNN_METRIC = "cosine"
LOGISTIC_C = 0.005

def sqrt_features(x):
    return np.sqrt(np.maximum(x, 0))

def train_voting_ensemble(x_train, y_train, weights=None):
    if weights is None:
        weights = [2, 2, 2, 1, 2, 3, 2]

    knn_pipe = make_pipeline(
        FunctionTransformer(sqrt_features),
        StandardScaler(),
        PCA(n_components=KNN_COMPONENTS, whiten=True, random_state=42),
        KNeighborsClassifier(
            n_neighbors=KNN_K,
            weights="distance",
            metric=KNN_METRIC,
        ),
    )

    lr_pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=LOGISTIC_C, max_iter=3000),
    )

    et_clf = ExtraTreesClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )

    rf_clf = RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )

    hgb_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=42,
        ),
    )

    svm_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        CalibratedClassifierCV(
            SVC(C=3.0, kernel="rbf", gamma="scale", random_state=42),
            cv=3,
            ensemble=False,
        ),
    )

    mlp_pipe = make_pipeline(
        StandardScaler(),
        PCA(n_components=0.95, random_state=42),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-2,
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
    )

    model = VotingClassifier(
        estimators=[
            ("knn", knn_pipe),
            ("logistic", lr_pipe),
            ("et", et_clf),
            ("rf", rf_clf),
            ("hgb", hgb_pipe),
            ("svm", svm_pipe),
            ("mlp", mlp_pipe),
        ],
        voting="soft",
        weights=weights,
        n_jobs=-1,
    )
    
    model.fit(x_train, y_train)
    return model