import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Завантаження даних
diabetes = datasets.load_diabetes()
X = diabetes.data
y = diabetes.target

# Поділ на тренувальні та тестові дані
Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.5, random_state=0)

# Створення моделі та тренування
regr = linear_model.LinearRegression()
regr.fit(Xtrain, ytrain)

# Прогнозування
ypred = regr.predict(Xtest)

# Вивід коефіцієнтів
print("Коефіцієнти моделі:", regr.coef_)
print("Зміщення (intercept):", regr.intercept_)
print("R² Score:", round(r2_score(ytest, ypred), 2))
print("MAE:", round(mean_absolute_error(ytest, ypred), 2))
print("MSE:", round(mean_squared_error(ytest, ypred), 2))

# Побудова графіку
fig, ax = plt.subplots()
ax.scatter(ytest, ypred, edgecolors=(0, 0, 0))
ax.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=4)
ax.set_xlabel('Виміряно')
ax.set_ylabel('Передбачено')
ax.set_title("Лінійна регресія: залежність передбачення від фактичних значень")
plt.show()
