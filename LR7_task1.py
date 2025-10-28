import pickle
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt

# 1. Вхідний файл
input_file = 'data_singlevar_regr.txt'

# 2. Завантаження даних
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# 3. Розбиття даних
num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# 4. Створення регресора
regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

# 5. Прогнозування
y_test_pred = regressor.predict(X_test)

# 6. Візуалізація
plt.scatter(X_test, y_test, color='green', label='Фактичні дані')
plt.plot(X_test, y_test_pred, color='black', linewidth=2, label='Прогноз')
plt.title("Лінійна регресія")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

# 7. Оцінка якості
print("Linear regressor performance:")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("Median absolute error =", round(sm.median_absolute_error(y_test, y_test_pred), 2))
print("Explained variance score =", round(sm.explained_variance_score(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))

# 8. Збереження моделі
output_model_file = 'model.pkl'
with open(output_model_file, 'wb') as f:
    pickle.dump(regressor, f)

# 9. Перевірка завантаженої моделі
with open(output_model_file, 'rb') as f:
    regressor_model = pickle.load(f)

y_test_pred_new = regressor_model.predict(X_test)
print("\nNew mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_new), 2))
