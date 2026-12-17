# Mall Customers K-Means
Segmenting mall customers into groups by annual income and spending score.

## What's inside
kmeans_mall_customers.py — scaling, choosing k with inertia and silhouette, the final model, cluster centers in the original units, plots, and a look at what each cluster means.

## Dataset

Download [Mall_Customers.csv](https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv) and save it as `Mall_Customers.csv` in the same folder as `kmeans_mall_customers.py`.

Open a terminal in that folder and run `python kmeans_mall_customers.py`.

## Results
Silhouette score picks k = 5 (about 0.55).

![Elbow method](./mall-customers-elbow.png)

Inertia drops quickly up to k = 5, then decreases more slowly.

![Silhouette score by k](./mall-customers-silhouette.png)

The silhouette score is highest at k = 5 (0.555), so the model uses five clusters.

![Mall customer clusters](./mall-customer-clusters.png)

Each dot represents a customer. The colors show the five groups based on annual income and spending score, and the black Xs mark the cluster centers.
