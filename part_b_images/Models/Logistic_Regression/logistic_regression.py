import numpy as np 
from sklearn.linear_model import LogisticRegression
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"
x=np.load(DATA_PATH/ "X.npy")
y=np.load(DATA_PATH/"Y.npy")
split_data=np.load(DATA_PATH/"split_indices.npz")

train=split_data["train"]
validation=split_data["validation"]
test=split_data["test"]

x_train=x[split_data["train"]]
y_train=y[split_data["train"]]

x_validation=x[split_data["validation"]]
y_validation=y[split_data["validation"]]

x_test=x[split_data["test"]]
y_test=y[split_data["test"]]

logistic_model=LogisticRegression(max_iter=1000)

logistic_model.fit(x_train,y_train)

