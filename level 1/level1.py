#====== LEVEL 1 - TASK 1: DATA CLEANING======
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR /"sentiment.csv")
print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated().sum())
print(df.columns.tolist())
print(df["Platform"].map(repr).value_counts())
df = df.drop(columns=["Unnamed: 0.1", "Unnamed: 0"])

text_cols = df.select_dtypes(include=["object", "string"]).columns
for col in text_cols:
    df[col] = df[col].str.strip()

print(df["Platform"].map(repr).value_counts())
print(df.shape)
print(df.duplicated().sum())
before = len(df)
df = df.drop_duplicates()
print("Removed:", before - len(df))
print(df.shape)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])
print(df["Timestamp"].dtype)
df.to_csv("cleaned_sentiment.csv", index=False)
print("Saved", df.shape)
stocks = pd.read_csv(BASE_DIR /"stock_prices.csv")

print(stocks.shape)
print(stocks.head())
print(stocks.dtypes)
print(stocks.isna().sum())
print(stocks[stocks.isna().any(axis=1)])
stocks["date"] = pd.to_datetime(stocks["date"])
stocks = stocks.sort_values(["symbol", "date"])

prev_close = stocks.groupby("symbol")["close"].shift(1)
stocks["open"] = stocks["open"].fillna(prev_close)
stocks["open"] = stocks["open"].fillna(stocks["close"])

stocks["high"] = stocks["high"].fillna(stocks[["open", "close"]].max(axis=1))
stocks["low"] = stocks["low"].fillna(stocks[["open", "close"]].min(axis=1))

print(stocks.isna().sum())
print("Duplicate rows in stocks:", stocks.duplicated().sum())
stocks.to_csv("cleaned_stock_prices.csv", index=False)
print("Saved", stocks.shape)

#======LEVEL 1 - TASK 2: EXPLORATORY DATA ANALYSIS (HOUSE PRICES)======
df2 = pd.read_csv(BASE_DIR /"house_prediction.csv")
print(df2.shape)
print(df2.head())
print(df2.columns.tolist())
cols = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", 'RM', "AGE", 
        "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"]
df2 = pd.read_csv(BASE_DIR /"house_prediction.csv", sep=r"\s+", header=None, names=cols)

print(df2.shape)
print(df2.head())
print(df2.isna().sum().sum())
print(df2.duplicated().sum())
pd.set_option("display.max_columns", None)

summary = pd.DataFrame({
    "mean": df2.mean(),
    "median": df2.median(),
    "mode": df2.mode().iloc[0],
    "std": df2.std()
})
print(summary.round(2))
fig, axes = plt.subplots(1, 2,  figsize=(12, 4))
sns.histplot(df2["MEDV"], kde=True, ax=axes[0])
axes[0].set_title("House prices (MEDV)")
sns.histplot(df2["CRIM"], kde=True, ax=axes[1])
axes[1].set_title("Crime rate (CRIM)")
plt.tight_layout()
plt.savefig("histogram.png")
plt.show()

fig, axes = plt.subplots(1, 2,  figsize=(12, 4))
sns.boxplot(x=df2["MEDV"], ax=axes[0])
axes[0].set_title("House prices (MEDV)")
sns.boxplot(x=df2["CRIM"], ax=axes[1])
axes[1].set_title("Crime rate (CRIM)")
plt.tight_layout()
plt.savefig("boxplots.png")
plt.show()
fig,axes = plt.subplots(1, 2, figsize=(12,4))
sns.scatterplot(data=df2, x="RM", y="MEDV", ax=axes[0])
axes[0].set_title("Rooms vs price")
sns.scatterplot(data=df2, x="LSTAT", y="MEDV", ax=axes[1])
axes[1].set_title("Lower-income % vs price")
plt.tight_layout()
plt.savefig("scatter.png")
plt.show()

print(df2.corr()["MEDV"].sort_values())
plt.figure(figsize=(10, 8))
sns.heatmap(df2.corr(), annot=True, fmt=".2f", cmap="coolwarm", annot_kws={"size": 8})
plt.title("Correlation heatmap")
plt.tight_layout()

plt.savefig("heatmap.png")
plt.show()

