import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
import numpy as np 

X = np.random.rand(100, 1)
y = 3 + 4 * X + 0.75 * np.random.rand(100, 1)

lin_reg = LinearRegression()
lin_reg.fit(X, y)

# y = a0 + a1X
a1 = lin_reg.coef_[0][0] 
a0 = lin_reg.intercept_[0]

plt.figure()
plt.scatter(X, y)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Lineer Regresyon")

for i in range(100):
    y_ = a0 + a1 * X
    plt.plot(X, y_, color="green", alpha=0.7)

plt.show()