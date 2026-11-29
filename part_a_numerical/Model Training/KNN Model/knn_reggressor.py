from sklearn.neighbors import  KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import pandas as pd 
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR.parent / "Data set" / "car dataset (encoded).csv")
numerical_features = ["Year","Engine HP","Engine Cylinders","Number of Doors","highway MPG","city mpg","Popularity","Make","Model"]


train_df=df[df["Dataset"]=="Train"]
validation_df=df[df["Dataset"]=="Validation"]
test_df=df[df["Dataset"]=="Test"]

X_train=train_df.drop(columns=["MSRP","Dataset"])
y_train=train_df["MSRP"]

X_validation=validation_df.drop(columns=["MSRP","Dataset"])
y_validation=validation_df["MSRP"]

X_test=test_df.drop(columns=["MSRP","Dataset"])
y_test=test_df["MSRP"]

scaler=StandardScaler()
X_train[numerical_features]=scaler.fit_transform(X_train[numerical_features])
X_validation[numerical_features]=scaler.transform(X_validation[numerical_features])
X_test[numerical_features]=scaler.transform(X_test[numerical_features])
knn= KNeighborsRegressor()
knn.fit(X_train,y_train)