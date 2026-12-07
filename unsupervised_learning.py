from scipy.cluster.hierarchy import dendrogram, linkage
from IPython.core.pylabtools import figsize
from SVM import fig
from sklearn.cluster import KMeans, AgglomerativeClustering
import pandas as pd 
import matplotlib.pyplot as plt 
import numpy as np 

data = pd.read_pickle("unsupervised_learning_dataset")
X = data.values

X[:, 0] = np.abs(2*min(X[:, 0])) + X[:, 0]
X[:, 1] = np.abs(2*min(X[:, 1])) + X[:, 1]

plt.figure()
plt.scatter(X[:, 0], X[:, 1], s=50, alpha=0.7, edgecolors="k")
plt.title("Müşteri Segmentasyonu")
plt.xlabel("Income")
plt.ylabel("Spending Score")


kmeans = KMeans(n_clusters=5)
kmeans.fit(X)
cluster_labels = kmeans.labels_
cluster_centers = kmeans.cluster_centers_

plt.figure(figsize=(15, 6))
plt.subplot(1,2,1)
plt.scatter(X[:, 0], X[:, 1],c=cluster_labels, s=50, alpha=0.7, edgecolors="k")
plt.title("Müşteri Segmentasyonu")
plt.xlabel("Income")
plt.ylabel("Spending Score")

plt.subplot(1,2,2)
linkage_matrix = linkage(X, method="ward")
dendrogram(linkage_matrix)
plt.title("Dendrogram - Müşteri Segmentasyonu")
plt.xlabel("Veri Noktaları")
plt.ylabel("Uzaklık")

plt.show()