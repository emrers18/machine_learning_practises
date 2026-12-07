import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.neighbors import KNeighborsRegressor

X = np.sort(5 * np.random.rand(40, 1), axis = 0) # 40 adet 0-5 arasında sayı FEATURES
y = np.sin(X).ravel() #target

# add noise
y[::5] += 1 *(0.5 - np.random.rand(8))

T = np.linspace(0, 5, 500)[:, np.newaxis]

for i,w in enumerate(["uniform", "distance"]):
    knn = KNeighborsRegressor(n_neighbors=5, weights=w)
    y_pred = knn.fit(X,y).predict(T)

    plt.subplot(2, 1, i+1)
    plt.scatter(X, y, color= "green", label = "data")
    plt.plot(T, y_pred, color = "blue", label = "prediction")
    plt.legend()
    plt.title(f"KNN Regressor weights: {w}")

plt.tight_layout()
plt.show()

