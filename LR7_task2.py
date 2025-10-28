import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
import pickle

# 1. Завантаження даних
input_file = 'data_regr_2.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# 2. Поділ на тренувальні та тестові дані
num_training = int(0.8 * len(X))
num_test = len(X) - num_training

# Тренувальні дані
X_train, y_train = X[:num_training], y[:num_training]

# Тестові дані
X_test, y_test = X[num_training:], y[num_training:]

# 3. Створення об’єкта лінійної регресії
linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)

# 4. Прогнозування
y_test_pred = linear_regressor.predict(X_test)

# 5. Візуалізація результатів
plt.scatter(X_test, y_test, color='green', label='Фактичні значення')
plt.plot(X_test, y_test_pred, color='black', linewidth=2, label='Прогноз')
plt.title("Лінійна регресія")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

# 6. Збереження моделі
output_model_file = 'model.pkl'
with open(output_model_file, 'wb') as f:
    pickle.dump(linear_regressor, f)
