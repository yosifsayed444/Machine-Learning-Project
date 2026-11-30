import numpy as np 
import pandas as pd
from sklearn.utils.multiclass import type_of_target
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import TargetEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR.parent / "Dataset" / "car dataset.csv")

df.info()
# df.describe()
# df.describe(include=["str"])
# print(df.isnull().sum())
df["Market Category"]=df["Market Category"].fillna("Unknown")
print(df["Market Category"].isnull().sum())
# print(df.isnull().sum())
print(df["Engine Fuel Type"].value_counts(dropna=False))
df=df.dropna(subset=["Engine Fuel Type"])
print(df.isnull().sum())

Q1=df["Engine HP"].quantile(0.25)
Q3=df["Engine HP"].quantile(0.75)
IQR=Q3-Q1
lower_bound=Q1-1.5*IQR
upper_bound=Q3+1.5*IQR
outliers=df[(df["Engine HP"]>upper_bound)|(df["Engine HP"]<lower_bound)]
print(len(outliers))
# df["Engine HP"]=df["Engine HP"].fillna(df["Engine HP"].median())
print(df.isnull().sum())
df["Engine Cylinders"]=df["Engine Cylinders"].astype("Int64")
print(df["Engine Cylinders"].value_counts(dropna=False))
# df["Engine Cylinders"]=df["Engine Cylinders"].fillna(df["Engine Cylinders"].median())
df["Engine Cylinders"] = df["Engine Cylinders"].astype("Int64")
print(df.isnull().sum())
df=df.dropna(subset=["Number of Doors"])
print(df.isnull().sum())
# print(f"duplicated values {df.duplicated().sum()}")
df=df.drop_duplicates()
# print(f"duplicated values {df.duplicated().sum()}")
# print(f"data shape:{df.shape}")
# print(df.describe())
# print(df.nlargest(10, "MSRP")[["Make", "Model", "Year", "MSRP"]])
# print(df.describe().T)
# print(df.nlargest(10, "highway MPG")[["Make", "Model", "Year", "highway MPG"]])
# print(df.nlargest(10, "city mpg")[["Make", "Model", "Year", "city mpg"]])
print(df.select_dtypes(include=["object"]).nunique().sort_values(ascending=False))
print(df["Market Category"].value_counts().head(10))
X=df.drop(columns=["MSRP"])
Y=df["MSRP"]

Y_bins = pd.qcut(Y, q=10, labels=False, duplicates="drop")

X_train, X_temp, Y_train, Y_temp, bins_train, bins_temp = train_test_split(X, Y, Y_bins,test_size=0.3,random_state=42,stratify=Y_bins)
X_value, X_test, Y_value, Y_test = train_test_split(X_temp, Y_temp,test_size=0.5,random_state=50,stratify=bins_temp)

hp_median = X_train["Engine HP"].median()
cylinders_median = X_train["Engine Cylinders"].median()

X_train["Engine HP"] = X_train["Engine HP"].fillna(hp_median)
X_value["Engine HP"] = X_value["Engine HP"].fillna(hp_median)
X_test["Engine HP"] = X_test["Engine HP"].fillna(hp_median)

X_train["Engine Cylinders"] = X_train["Engine Cylinders"].fillna(cylinders_median)
X_value["Engine Cylinders"] = X_value["Engine Cylinders"].fillna(cylinders_median)
X_test["Engine Cylinders"] = X_test["Engine Cylinders"].fillna(cylinders_median)

X_train["Engine Cylinders"] = X_train["Engine Cylinders"].astype("Int64")
X_value["Engine Cylinders"] = X_value["Engine Cylinders"].astype("Int64")
X_test["Engine Cylinders"] = X_test["Engine Cylinders"].astype("Int64")
X_train_eda = X_train.copy()
X_value_eda = X_value.copy()
X_test_eda = X_test.copy()

X_train_eda["MSRP"] = Y_train
X_value_eda["MSRP"] = Y_value
X_test_eda["MSRP"] = Y_test
X_train_eda["Dataset"] = "Train"
X_value_eda["Dataset"] = "Validation"
X_test_eda["Dataset"] = "Test"
eda_df = pd.concat([X_train_eda, X_value_eda, X_test_eda])
print(eda_df.shape)
print(eda_df.info())
# eda_df.to_csv("../Data set/car dataset (EDA).csv", index=False)
# print(X_train.shape , X_test.shape , X_value.shape)
low_cardinality=["Transmission Type","Driven_Wheels","Vehicle Size","Engine Fuel Type","Vehicle Style"]
encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False).set_output(transform="pandas")
X_train_encoded=encoder.fit_transform(X_train[low_cardinality])
X_value_encoded = encoder.transform(X_value[low_cardinality])
X_test_encoded = encoder.transform(X_test[low_cardinality])
# print(X_train_encoded.shape)
# print(X_test_encoded.shape)
# print(X_value_encoded.shape)
# print(encoder.get_feature_names_out())
X_train_final=pd.concat([X_train.drop(columns=low_cardinality),X_train_encoded],axis=1)
X_value_final=pd.concat([X_value.drop(columns=low_cardinality),X_value_encoded],axis=1)
X_test_final=pd.concat([X_test.drop(columns=low_cardinality),X_test_encoded],axis=1)
print(X_train_final.shape)
print(X_value_final.shape)
print(X_test_final.shape)
print(X_train["Make"].value_counts())
print(X_train["Make"].value_counts().value_counts())
# print(df["Vehicle Style"].unique())
# print(df["Vehicle Style"].nunique())
encoder_t=TargetEncoder(target_type="continuous").set_output(transform="pandas")
target_encoded_frames=["Make","Model"]
Y_train=Y_train.astype(float)
X_train_target_encoded=encoder_t.fit_transform(X_train[target_encoded_frames],Y_train)
X_value_target_encoded = encoder_t.transform(X_value[target_encoded_frames])
X_test_target_encoded = encoder_t.transform(X_test[target_encoded_frames])
print(X_train_target_encoded.shape)
print(X_value_target_encoded.shape)
print(X_test_target_encoded.shape)
X_train_final=pd.concat([X_train_final.drop(columns=target_encoded_frames),X_train_target_encoded],axis=1)
X_value_final=pd.concat([X_value_final.drop(columns=target_encoded_frames),X_value_target_encoded],axis=1)
X_test_final=pd.concat([X_test_final.drop(columns=target_encoded_frames),X_test_target_encoded],axis=1)
print(X_train["Market Category"].value_counts().head(10))
mlb=MultiLabelBinarizer()

X_train_market=X_train["Market Category"].apply(lambda x: [i.strip() for i in x.split(",")])
X_value_market=X_value["Market Category"].apply(lambda x: [i.strip() for i in x.split(",")])
X_test_market=X_test["Market Category"].apply(lambda x: [i.strip() for i in x.split(",")])
X_train_market_encoded=pd.DataFrame(mlb.fit_transform(X_train_market),columns=mlb.classes_,index=X_train.index)
X_value_market_encoded=pd.DataFrame(mlb.transform(X_value_market),columns=mlb.classes_,index=X_value.index)
X_test_market_encoded=pd.DataFrame(mlb.transform(X_test_market),columns=mlb.classes_,index=X_test.index)
X_train_final=pd.concat([X_train_final.drop(columns=["Market Category"]),X_train_market_encoded],axis=1)
X_value_final=pd.concat([X_value_final.drop(columns=["Market Category"]),X_value_market_encoded],axis=1)
X_test_final=pd.concat([X_test_final.drop(columns=["Market Category"]),X_test_market_encoded],axis=1)



X_train_final["MSRP"]=Y_train
X_value_final["MSRP"]=Y_value
X_test_final["MSRP"]=Y_test

X_train_final["Dataset"]="Train"
X_value_final["Dataset"]="Validation"
X_test_final["Dataset"]="Test"

final_df=pd.concat([X_train_final,X_value_final,X_test_final])
final_df.to_csv(BASE_DIR.parent / "Dataset" / "car dataset (encoded).csv", index=False)



