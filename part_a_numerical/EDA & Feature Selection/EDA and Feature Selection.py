from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
sns.set_theme(style="whitegrid")
plt.style.use("dark_background")
BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "Dataset" / "car dataset (EDA).csv")
print(df.head())
df.info()
print(df.describe())
print(df.isnull().sum())
plt.figure(figsize=(10,6))
plt.hist(df["MSRP"],bins=30)
plt.title("Distribution of MSRP")
plt.xlabel("MSRP")
plt.ylabel("Frequency")
# plt.savefig("../Plots/MSRP Histogram.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(10,6))
sns.histplot(data=df,x="MSRP",kde=True)
plt.title("Distribution of MSRP")
plt.xlabel("MSRP")
plt.ylabel("Frequency")
plt.xlim(0,150000)
plt.tight_layout()
# plt.savefig("../Plots/MSRP Distribution.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(6,4))
plt.boxplot(df["MSRP"],vert=False)
plt.xlim(0,150000)
plt.title("Box Plot of MSRP")
plt.xlabel("MSRP")
plt.tight_layout()
# plt.savefig("../Plots/MSRP Box Plot.png", dpi=300, bbox_inches="tight")
plt.show()


make_analysis=df.groupby("Make",as_index=False)["MSRP"].agg(["mean","median","count"]).reset_index(drop=True).sort_values("mean",ascending=False).head(10)
plt.figure(figsize=(10,6))
bar = plt.bar(make_analysis["Make"], make_analysis["mean"])
plt.title("The MSRP by Make")
plt.xlabel("Make")
plt.ylabel("MSRP")
plt.bar_label(bar,fmt="%.0f",padding=3)
plt.tight_layout()
# plt.savefig("../Plots/Average MSRP by Make.png", dpi=300, bbox_inches="tight")
plt.show()



plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x="Engine HP",y="MSRP",alpha=0.5)
plt.title("The corr between Engine and MSRP")
plt.xlabel("Engine HP")
plt.ylabel("MSRP")
plt.tight_layout()
# plt.savefig("../Plots/Engine HP vs MSRP.png", dpi=300, bbox_inches="tight")
plt.show()

plt.figure(figsize=(18,12))
order = df.groupby("Vehicle Style")["MSRP"].median().sort_values().index
sns.boxplot(data=df,x="Vehicle Style",y="MSRP",order=order)
plt.title("The outlier of Vehicle Style by MSRP")
plt.xlabel("Vehicle Style")
plt.ylabel("MSRP")
plt.xticks(rotation=45)
plt.tight_layout()
# plt.savefig("../Plots/MSRP by Vehicle Style.png", dpi=300, bbox_inches="tight")
plt.show()


vehicle_style_distribution=df["Vehicle Style"].value_counts().sort_values(ascending=False)
plt.figure(figsize=(10,6))
vehicle_style_distribution.plot(kind="bar")
plt.title("Vehicle Style Distribution")
plt.xlabel("Vehicle Style")
plt.ylabel("Counting")
plt.tight_layout()
# plt.savefig("../Plots/Vehicle Style Distribution.png", dpi=300, bbox_inches="tight")
plt.show()



Engine_Fuel_Type_distribution=df["Engine Fuel Type"].value_counts().sort_values(ascending=False)
plt.figure(figsize=(10,6))
vehicle_style_distribution.plot(kind="bar")
plt.title("Engine Fuel Type Distribution")
plt.xlabel("Engine Fuel Type")
plt.ylabel("Counting")
plt.tight_layout()
# plt.savefig("../Plots/Engine Fuel Type Distribution.png", dpi=300, bbox_inches="tight")
# plt.show()


plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x="city mpg",y="highway MPG",alpha=0.5)
plt.title("The corr between City MPG and Highway MPG")
plt.xlabel("City MPG")
plt.ylabel("Highway MPG")
plt.tight_layout()
# plt.savefig("../Plots/City MPG vs Highway MPG.png", dpi=300, bbox_inches="tight")
plt.show()


plt.figure(figsize=(10,6))
sns.histplot(data=df,x="Engine HP",kde=True)
plt.title("Distribution of Engine HP")
plt.xlabel("Engine HP")
plt.ylabel("Frequency")
plt.xlim(0,800)
plt.tight_layout()
# plt.savefig("../Plots/Engine HP Distribution.png", dpi=300, bbox_inches="tight")
plt.show()



corr_matrix=df.corr(numeric_only=True)

plt.figure(figsize=(10,6))
sns.heatmap(corr_matrix,annot=True,cmap="coolwarm",fmt=".2f")
plt.title("The Corr Between All Numerical Columns")
plt.tight_layout()
# plt.savefig("../Plots/Correlation Matrix.png", dpi=300, bbox_inches="tight")
plt.show()






# Correlation between Encoded Features and MSRP
encoded_df = pd.read_csv(BASE_DIR / "Dataset" / "car dataset (encoded).csv")
onehot_columns = [
    col for col in encoded_df.columns
    if col.startswith(("Transmission Type_","Driven_Wheels_","Vehicle Size_","Engine Fuel Type_","Vehicle Style_"))]
target_columns = ["Make", "Model"]
numerical_columns =["Year", "Engine HP", "Engine Cylinders","Number of Doors", "highway MPG","city mpg", "Popularity", "MSRP", "Dataset"]
mlb_columns = [
    col for col in encoded_df.columns
    if col not in onehot_columns
    and col not in target_columns
    and col not in numerical_columns]

encoded_columns = onehot_columns + target_columns + mlb_columns

encoded_corr = encoded_df[encoded_columns + ["MSRP"]].corr(numeric_only=True)

plt.figure(figsize=(8, 12))
sns.heatmap(encoded_corr[["MSRP"]].drop("MSRP"),annot=True,cmap="vlag",fmt=".2f",center=0)

plt.title("Correlation Between Encoded Features and MSRP")
plt.xlabel("MSRP")
plt.ylabel("Encoded Features")
plt.tight_layout()
plt.savefig(BASE_DIR / "Plots" / "Encoded Features vs MSRP.png",dpi=300, bbox_inches="tight")
plt.show()
