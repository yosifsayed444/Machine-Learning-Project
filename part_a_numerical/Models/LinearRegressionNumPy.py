from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.style.use("dark_background")

class LinearRegressionNumPy:
    def __init__(self, learning_rate=0.01, max_iterations=1000):
        self.max_iters = max_iterations
        self.learning_rate = learning_rate  # hyperparameter to tune

        self.weights, self.intercept = None, None

        self.x_min, self.x_range = None, None # x_range is max-min
        self.y_min, self.y_range = None, None

    def _cost(self, x, t, weights):
        rows = x.shape[0]

        y_pred = np.dot(x, weights)
        error = y_pred - t

        return error.T.dot(error) / (2 * rows)

    def _func_derv(self, x, t, weights):
        rows = x.shape[0]

        y_pred = np.dot(x, weights)
        error = y_pred - t

        return x.T.dot(error) / rows

    def _gradient_descent(self, X, t):
        rows, columns = X.shape
        iter = 0
        current_weights = np.zeros(columns)

        while self.max_iters > iter:
            gradient = self._func_derv(X, t, current_weights)
            current_weights -= gradient * self.learning_rate

            iter += 1

        self.intercept = current_weights[0]
        self.weights = current_weights[1:]

    def _scale_x(self, X):
        return (X - self.x_min) / self.x_range

    def fit(self, X, t):
        self.x_min = X.min(axis=0)
        self.x_range = X.max(axis=0) - self.x_min
        self.x_range[self.x_range == 0] = 1  # avoid divide by zero

        self.y_min = t.min()
        self.y_range = t.max() - self.y_min
        if self.y_range == 0:
            self.y_range = 1

        X_scaled = self._scale_x(X)
        t_scaled = (t - self.y_min) / self.y_range

        X_scaled = np.hstack((np.ones((X_scaled.shape[0], 1)), X_scaled))
        self._gradient_descent(X_scaled, t_scaled)

    def predict(self, X):
        X_scaled = self._scale_x(X)
        y_scaled = np.dot(X_scaled, self.weights) + self.intercept
        return y_scaled * self.y_range + self.y_min  # return orginial MSRP

# load the cleaned data
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "Dataset" / "car dataset (encoded).csv")

train_df = df[df["Dataset"] == "Train"]
val_df   = df[df["Dataset"] == "Validation"]
test_df  = df[df["Dataset"] == "Test"]

feature_cols = [c for c in df.columns if c not in ("MSRP", "Dataset")]
X_train = train_df[feature_cols].to_numpy(dtype=float)
y_train = train_df["MSRP"].to_numpy(dtype=float)
X_val   = val_df[feature_cols].to_numpy(dtype=float)
y_val   = val_df["MSRP"].to_numpy(dtype=float)
X_test  = test_df[feature_cols].to_numpy(dtype=float)
y_test  = test_df["MSRP"].to_numpy(dtype=float)

# tune the learning rate
learning_rates = [0.0001, 0.001, 0.01, 0.05, 0.1]
best_lr, best_error = None, float('inf')

for lr in learning_rates:
    model = LinearRegressionNumPy(learning_rate=lr)
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    error = np.mean((predictions - y_val) ** 2)

    if error < best_error:
        best_error, best_lr = error, lr

# training final model
final_model = LinearRegressionNumPy(learning_rate=best_lr)
final_model.fit(X_train, y_train)
test_pred = final_model.predict(X_test)

# 4 Evaluation
for name, X, y in [("Train", X_train, y_train),
                   ("Validation", X_val, y_val),
                   ("Test", X_test, y_test)]:

    pred = final_model.predict(X)
    errors = pred - y

    print("-----", name, "-----")
    print("MAE :", np.mean(np.abs(errors)))
    print("RMSE:", np.sqrt(np.mean(errors ** 2)))
    print("R^2 :", 1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2))

    plt.scatter(y, pred)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")  # perfect line
    plt.xlabel("Actual MSRP")
    plt.ylabel("Predicted MSRP")
    plt.title(f"{name}: Predicted vs Actual")
    plt.show()
