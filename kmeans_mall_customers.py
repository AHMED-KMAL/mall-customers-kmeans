
# ======================================================================
# 1) Libraries
# ----------------------------------------------------------------------
# pandas: reading the data
# numpy: array operations
# StandardScaler: scales the columns so they are all on the same scale
# KMeans: the model
# silhouette_score: the metric we use to choose k
# ======================================================================
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# ======================================================================
# 2) Read the data and take a quick look
# ----------------------------------------------------------------------
# Before any model we check: number of rows, column types, missing values.
# K-Means does not accept NaN.
# ======================================================================
# %%
df = pd.read_csv(r"D:\wael\k-means\Mall_Customers.csv")

print("shape:", df.shape)
print(df.dtypes)
print("\nmissing values:\n", df.isna().sum())
print(df.head())


# ======================================================================
# 3) Choosing the features
# ----------------------------------------------------------------------
# Our columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
#
# - CustomerID: an ID number, not a feature. If you feed it to the model it splits on it.
# - Gender: text, needs encoding. Not useful here because the goal is to split by buying behaviour.
# - Age: numeric and we can use it (we try it in section 10).
#
# The classic choice on this data: annual income + spending score, because those two
# describe how the customer behaves in the store.
# ======================================================================
# %%
features = ["Annual Income (k$)", "Spending Score (1-100)"]

X = df[features].values
print(X.shape)


# ======================================================================
# 4) Scaling
# ----------------------------------------------------------------------
# Income runs from 15 to 137 and spending from 1 to 99. Without scaling, income would
# dominate the distance calculation. StandardScaler makes every column mean=0 and std=1.
# ======================================================================
# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("mean:", X_scaled.mean(axis=0).round(3))
print("std :", X_scaled.std(axis=0).round(3))


# ======================================================================
# 5) Choosing the number of clusters k
# ----------------------------------------------------------------------
# - inertia: sum of squared distances to the centers. It drops as k grows, so it can't
#   compare different k values on its own, but it shows where the slope flattens.
# - silhouette: from -1 to 1, higher is better, and this is what we choose with.
#
# On this data, the highest silhouette comes out at k = 5 (about 0.55).
# ======================================================================
# %%
results = []

for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=50, random_state=1)
    labels = km.fit_predict(X_scaled)
    s = silhouette_score(X_scaled, labels)
    results.append((k, km.inertia_, s))
    print(f"k={k}  inertia={km.inertia_:8.1f}  silhouette={s:.3f}")

best_k = max(results, key=lambda r: r[2])[0]
print("\nbest k by silhouette:", best_k)

# %%
ks = [r[0] for r in results]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ax[0].plot(ks, [r[1] for r in results], marker="o")
ax[0].set_xlabel("k")
ax[0].set_ylabel("Inertia")
ax[0].set_title("Elbow Method")

ax[1].plot(ks, [r[2] for r in results], marker="o", color="green")
ax[1].set_xlabel("k")
ax[1].set_ylabel("Silhouette score")
ax[1].set_title("Silhouette by k")

plt.tight_layout()
plt.show()


# ======================================================================
# 6) Running the final model
# ----------------------------------------------------------------------
# n_init=50: K-Means starts from random centers, so it can land in a local solution.
# It tries 50 starts and keeps the best one.
# random_state=1: fixes the randomness so the result repeats.
# ======================================================================
# %%
k = best_k   # change it if you want a specific k

kmeans = KMeans(n_clusters=k, n_init=50, random_state=1)
clusters = kmeans.fit_predict(X_scaled)

df["cluster"] = clusters
print(pd.Series(clusters).value_counts().sort_index())


# ======================================================================
# 7) Centers in the original units
# ----------------------------------------------------------------------
# The centers are computed on the scaled data, so we map them back to income in k$
# and spending score with inverse_transform, so we can understand each group.
# ======================================================================
# %%
centers = pd.DataFrame(
    scaler.inverse_transform(kmeans.cluster_centers_),
    columns=features
).round(1)

centers["customers"] = pd.Series(clusters).value_counts().sort_index().values
print(centers)


# ======================================================================
# 8) Plotting
# ----------------------------------------------------------------------
# We plot on the scaled data so both axes are on the same scale, and the centers as X.
# ======================================================================
# %%
plt.figure(figsize=(8, 6))

for c in range(k):
    plt.scatter(X_scaled[clusters == c, 0], X_scaled[clusters == c, 1],
                s=25, label=f"Cluster {c+1}")

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=250, c="black", marker="X", label="Centers")

plt.xlabel(f"{features[0]} (scaled)")
plt.ylabel(f"{features[1]} (scaled)")
plt.title(f"Mall Customers - K-Means (k={k})")
plt.legend()
plt.show()


# ======================================================================
# 9) Interpreting the clusters
# ----------------------------------------------------------------------
# The average per group shows the kind of customer:
# high income + high spending = the target customer
# high income + low spending = cautious customer (can be reached with offers)
# low income + high spending = impulsive customer
# low income + low spending = thrifty customer
# middle income = the average customer
# ======================================================================
# %%
summary = df.groupby("cluster")[features].agg(["mean", "count"]).round(1)
print(summary)

# gender split inside each cluster (optional)
print("\ngender split:\n", pd.crosstab(df["cluster"], df["Gender"]))


# ======================================================================
# 10) Experiment: what if we add Age
# ----------------------------------------------------------------------
# You'll see the highest silhouette drop from 0.55 to 0.43, because in bigger spaces
# points sit farther apart mathematically.
# Takeaway: don't compare silhouette between different feature sets, only between k
# values on the same features.
# ======================================================================
# %%
features_more = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X_more = StandardScaler().fit_transform(df[features_more].values)

best = None
for k2 in range(2, 11):
    km2 = KMeans(n_clusters=k2, n_init=50, random_state=1)
    lab2 = km2.fit_predict(X_more)
    s2 = silhouette_score(X_more, lab2)
    if best is None or s2 > best[1]:
        best = (k2, s2)

print(f"with Age added -> best k = {best[0]}, silhouette = {best[1]:.3f}")
print("compare with the 2-feature run above")
