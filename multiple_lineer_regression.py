from sklearn.metrics import mean_squared_error
from sklearn.model_selection._split import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_diabetes
import numpy as np 
import matplotlib.pyplot as plt 

"""y = a0 + a1 * X = linear regression
y = a0 + a1x1 + a2x2 + ... + anxn = multi variable linear regression
y = a0 + a1x1 + a2x2 


X = np.random.rand(100, 2) #100 değişken 2 boyut x1 ve x2
coef = np.array([3, 5])
y = np.random.rand(100) + np.dot(X, coef)

lin_reg = LinearRegression()
lin_reg.fit(X, y)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(X[:, 0], X[:, 1], y)
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("y")

x1, x2 = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 10))
y_pred = lin_reg.predict(np.array([x1.flatten(), x2.flatten()]).T)
ax.plot_surface(x1, x2, y_pred.reshape(x1.shape), alpha=0.3)


plt.title("Multi Variable Linear Regression")
plt.show()
"""

diabetes = load_diabetes()

X = diabetes.data
y = diabetes.target 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_pred=lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE: ", rmse)


