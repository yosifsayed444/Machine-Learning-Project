import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
plt.style.use("dark_background")

class LinearRegressionSklearn:
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = MinMaxScaler()

    def fit(self, X, t):
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, t)

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    @property
    def weights(self):
        return self.model.coef_

    @property
    def intercept(self):
        return self.model.intercept_


#  load the cleaned data
BASE_DIR = Path(__file__).resolve().parent

# DATA_PATH = BASE_DIR / "Dataset" / "car dataset (encoded).csv"
df = pd.read_csv(r"D:\python\machine learning project\Machine-Learning-Project\part_a_numerical\Dataset\car dataset (encoded).csv")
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

# train
sk_model = LinearRegressionSklearn()
sk_model.fit(X_train, y_train)

# 4 Evaluation
for name, X, y in [("Train", X_train, y_train),
                ("Validation", X_val, y_val),
                ("Test", X_test, y_test)]:


    pred = sk_model.predict(X)
    errors = pred - y

    print("-----", name, "-----")
    print("MAE :", np.mean(np.abs(errors)))
    print("RMSE:", np.sqrt(np.mean(errors ** 2)))
    print("R^2 :", 1 - np.sum(errors ** 2) / np.sum((y - y.mean()) ** 2))

    plt.scatter(y, pred)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")  # perfect line
    plt.xlabel("Actual MSRP")
    plt.ylabel("Predicted MSRP")
    plt.title(f"Sklearn {name}: Predicted vs Actual")
    # plt.show()



# Test Error Analysis

test_pred = sk_model.predict(X_test)

test_results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": test_pred
})

test_results["Error"] = test_results["Actual"] - test_results["Predicted"]
test_results["Absolute Error"] = test_results["Error"].abs()

print("\n----- Top 10 Test Errors -----")
print(test_results.nlargest(10, "Absolute Error"))



# Evaluation without extreme high-price cars (Diagnostic only)

normal_mask = y_test <= 500000

normal_actual = y_test[normal_mask]
normal_predicted = test_pred[normal_mask]

normal_errors = normal_predicted - normal_actual

print(" Test without cars above 500000 ")
print("MAE :", np.mean(np.abs(normal_errors)))
print("RMSE:", np.sqrt(np.mean(normal_errors ** 2)))

r2 = 1 - (
np.sum(normal_errors ** 2) /np.sum((normal_actual - normal_actual.mean()) ** 2))

print("R^2 :", r2)
print("Number of cars:", len(normal_actual))
