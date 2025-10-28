import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# 1. Генерація даних
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X ** 2 + X + 2 + np.random.randn(m, 1)

# 2. Лінійна регресія
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin_pred = lin_reg.predict(X)

# 3. Поліноміальна регресія
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

lin_reg_poly = LinearRegression()
lin_reg_poly.fit(X_poly, y)
y_poly_pred = lin_reg_poly.predict(X_poly)

# 4. Вивід коефіцієнтів
print("Коефіцієнти лінійної регресії:", lin_reg.coef_)
print("Коефіцієнти поліноміальної регресії:", lin_reg_poly.coef_)
print("Зміщення (intercept):", lin_reg_poly.intercept_)

# 5. Графіки
plt.scatter(X, y, color='green', label='Дані')
plt.plot(X, y_lin_pred, color='blue', linewidth=2, label='Лінійна регресія')
plt.plot(X, y_poly_pred, color='red', linewidth=2, label='Поліноміальна регресія')
plt.title("Завдання 8.2: Лінійна та поліноміальна регресія")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()
