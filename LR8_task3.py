import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Генерація даних (твій варіант — 12 → варіант 2)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X**2 + X + 2 + np.random.randn(m, 1)

# 2. Поділ на тренувальні та тестові
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Побудова кривих навчання для різних ступенів
degrees = [1, 2, 15]

for degree in degrees:
    train_errors = []
    test_errors = []
    sizes = np.linspace(1, len(X_train), 20, dtype=int)

    for m in sizes:
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_poly_train = poly.fit_transform(X_train[:m])
        X_poly_test = poly.transform(X_test)

        model = LinearRegression()
        model.fit(X_poly_train, y_train[:m])

        y_train_predict = model.predict(X_poly_train)
        y_test_predict = model.predict(X_poly_test)

        train_errors.append(mean_squared_error(y_train[:m], y_train_predict))
        test_errors.append(mean_squared_error(y_test, y_test_predict))

    # Побудова графіку
    plt.plot(sizes, train_errors, "r-+", linewidth=2, label="помилка навчання")
    plt.plot(sizes, test_errors, "b-", linewidth=2, label="помилка перевірки")
    plt.title(f"Криві навчання (ступінь = {degree})")
    plt.xlabel("Кількість навчальних прикладів")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.show()
