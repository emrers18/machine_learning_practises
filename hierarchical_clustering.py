from scipy.cluster.hierarchy import dendrogram, linkage 
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt 

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42)

plt.figure()
plt.scatter(X[:, 0], X[:, 1])
plt.title("Örnek Veri")

linkeage_methods = ["ward", "single", "average", "complete"]

plt.figure()
for i, linkeage_method in enumerate(linkeage_methods, 1):
    model = AgglomerativeClustering(n_clusters=4, linkage=linkeage_method)
    cluster_labels = model.fit_predict(X)

    plt.subplot(2, 4, i)
    plt.title(f"{linkeage_method.capitalize()} Linkeage Dendogram")
    dendrogram(linkage(X, method=linkeage_method), no_labels=True)
    plt.xlabel("Veri Noktaları")
    plt.ylabel("Uzaklık")

    plt.subplot(2, 4, i+4)
    plt.scatter(X[:, 0], X[:, 1], c=cluster_labels, cmap="viridis")
    plt.title(f"{linkeage_method.capitalize()} Linkeage Clustering")
    plt.xlabel("X")
    plt.ylabel("y")
















plt.show()
