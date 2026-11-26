import numpy as np 
from sklearn.model_selection import train_test_split
from pathlib import Path 
BASE_DIR =Path(__file__).resolve().parent

DATA_PATH = BASE_DIR.parent / "output" / "prepared" 
x=np.load(DATA_PATH / "X.npy")
y=np.load(DATA_PATH / "y.npy")
indices=np.arange(len(y))

train_indices,temp_indices=train_test_split(indices,test_size=0.3,stratify=y ,random_state=42)
validation_indices , test_indices=train_test_split(temp_indices,test_size=0.5,random_state=42 , stratify=y[temp_indices])

np.savez(DATA_PATH / "split_indices.npz",train=train_indices,validation=validation_indices,test=test_indices)

print(len(train_indices),len(validation_indices),len(test_indices))