from sklearn.linear_model import LinearRegression
import pandas as pd 
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR.parent / "Data set" / "car dataset (encoded).csv")


train_df=df[df["Dataset"]=="Train"]
validation_df=df[df["Dataset"]=="Validation"]
test_df=df[df["Dataset"]=="Test"]

X_train=train_df.drop(columns=["MSRP","Dataset"])
y_train=train_df["MSRP"]

X_validation=validation_df.drop(columns=["MSRP","Dataset"])
y_validation=validation_df["MSRP"]

X_test=test_df.drop(columns=["MSRP","Dataset"])
y_test=test_df["MSRP"]

linear_model=LinearRegression()
linear_model.fit(X_train,y_train)