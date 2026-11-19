import numpy as np 
from sklearn.cluster import KMeans
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent.parent / "output" / "prepared"
x=np.load(DATA_PATH/ "X.npy")

split_data=np.load(DATA_PATH/"split_indices.npz")

train=split_data["train"]
validation=split_data["validation"]
test=split_data["test"]

x_train=x[split_data["train"]]
x_validation=x[split_data["validation"]]
x_test=x[split_data["test"]]

k_mean_model=KMeans(n_clusters=5 , random_state= 42)
k_mean_model.fit(x_train)


