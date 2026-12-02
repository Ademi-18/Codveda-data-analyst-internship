#======LEVEL 2 - TASK 1: LINEAR REGRESSION======
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

cols = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", 
        "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"]
df = pd.read_csv(BASE_DIR /"house_prediction.csv", sep=r"\s+", header=None, names=cols )

X = df[["RM"]]
y = df["MEDV"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

model = LinearRegression()
model.fit(X_train,y_train)

print("Intercept:",model.intercept_)
print("Coefficient (RM):", model.coef_[0])

y_pred = model.predict(X_test)
print("R-squared:",  r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, label="Actual prices")
plt.plot(X_test, y_pred, color="red",label="Model Line")
plt.xlabel("Average rooms (RM)")
plt.ylabel("Price in $1000s (MEDV)")
plt.title("Predicting price from rooms")
plt.legend()
plt.savefig(BASE_DIR /"regression.png")
plt.show()


#======LEVEL 2 - TASK 2: K-MEANS CLUSTERING (IRIS)======
iris = pd.read_csv(BASE_DIR /"iris.csv")
print(iris.shape)
print(iris.head())
print(iris.isna().sum())
print(iris["species"].value_counts())
from sklearn.preprocessing import StandardScaler

features = iris[["sepal_length", "sepal_width",  "petal_length", "petal_width"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

print(X_scaled[:5])
print(X_scaled.mean(axis=0).round(2))
print(X_scaled.std(axis=0).round(2))
from sklearn.cluster import KMeans

inertias = []
for k in range(1, 11):
    km= KMeans(n_clusters=k,  n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

print([round(i, 1)for i in inertias])

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("inertia")
plt.title("Elbow method")
plt.savefig(BASE_DIR /"elbow.png")
plt.show()
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
iris["cluster"] =  kmeans.fit_predict(X_scaled)

print(iris["cluster"].value_counts().sort_index())
print(pd.crosstab(iris["cluster"], iris["species"]))
centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.figure(figsize=(8, 5))
plt.scatter(iris["petal_length"], iris["petal_width"], c=iris["cluster"], cmap="viridis", s=60)
plt.scatter(centers[:, 2], centers[:, 3], color="red", marker="X", s=250, label="Centres")
plt.xlabel("Petal length")
plt.ylabel("Petal width")
plt.title("K-means clusters (k = 3)")
plt.legend()
plt.savefig(BASE_DIR /"clusters.png")
plt.show()


