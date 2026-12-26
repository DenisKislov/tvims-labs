import numpy as np
import pandas as pd
from scipy.stats import norm


# Задание 1. Подготовка данных

table = pd.read_csv("House_Price.csv")
table_chisl = table.select_dtypes(include="number")
table_cor = table_chisl.corr()

cnt_str = table_cor.shape[0]
cnt_stolb = table_cor.shape[1]

to_delete = set()

for i in range(cnt_str):
    for j in range(i):
        x = table_cor.columns[i]
        y = table_cor.columns[j]

        if x == "price" or y == "price":
            continue

        if x in to_delete or y in to_delete:
            continue

        if abs(table_cor.iloc[i, j]) > 0.9:
            if abs(table_cor.loc[x, "price"]) > abs(table_cor.loc[y, "price"]):
                to_delete.add(y)
            else:
                to_delete.add(x)

print("Сильно коррелированные признаки:", to_delete)

table = table.drop(columns=list(to_delete))

table = table.drop(columns="bus_ter")
table["waterbody"] = table["waterbody"].fillna("unknown")
table["n_hos_beds"] = table["n_hos_beds"].fillna(table["n_hos_beds"].median())

numeric_columns = table.select_dtypes(include="number").drop(columns="price").columns.tolist()

table = pd.get_dummies(
    table,
    columns=["waterbody", "airport"],
    drop_first=True,
    dtype=int
)

y = table["price"]

for col in numeric_columns:
    x = table[col]

    r1 = abs(x.corr(y))
    r2 = -1
    r3 = -1

    if (x > 0).all():
        r2 = abs(np.log(x).corr(y))

    if (x >= 0).all():
        r3 = abs(np.sqrt(x).corr(y))

    print(col, ":", r1, r2, r3)

    if r2 > r1 and r2 >= r3:
        table[col] = np.log(x)
        print("Выбран логарифм")

    elif r3 > r1 and r3 > r2:
        table[col] = np.sqrt(x)
        print("Выбран квадратный корень")

    else:
        print("Без изменений")

print("Размер таблицы:", table.shape)
print("Количество пропусков:", table.isna().sum().sum())


# Задание 2. Линейная регрессия

def lin_reg(columns):
    X = table[columns].to_numpy(dtype=float)
    y = table["price"].to_numpy(dtype=float)

    n = X.shape[0]
    k = X.shape[1]

    X = np.column_stack((np.ones(n), X))

    beta = np.linalg.inv(X.T @ X) @ X.T @ y

    y_pred = X @ beta

    errors = y - y_pred

    sigma2 = np.sum(errors ** 2) / (n - k - 1)

    return beta, y_pred, errors, sigma2, X


columns = table.drop(columns="price").columns.tolist()

beta, y_pred, errors, sigma2, X = lin_reg(columns)

print("\nНачальная модель")
print("Коэффициенты:", beta)
print("Первые 5 предсказаний:", y_pred[:5])
print("Первые 5 остатков:", errors[:5])
print("Дисперсия ошибок:", sigma2)


# Задание 3. Проверка значимости коэффициента

def significance(beta, sigma2, X, s):
    cov = sigma2 * np.linalg.inv(X.T @ X)

    D = cov[s, s]

    z = beta[s] / np.sqrt(D)

    p = 2 * norm.sf(abs(z))

    return D, z, p


print("\nЗначимость коэффициентов:")

for s in range(len(beta)):
    D, z, p = significance(beta, sigma2, X, s)

    if s == 0:
        name = "beta0"
    else:
        name = columns[s - 1]

    print(name, "D =", D, "z =", z, "p-value =", p)


print("\nОтбор переменных:")

while True:
    beta, y_pred, errors, sigma2, X = lin_reg(columns)

    max_p = -1
    worst_col = None

    for col in columns:
        if col not in numeric_columns:
            continue

        s = columns.index(col) + 1

        D, z, p = significance(beta, sigma2, X, s)

        if p > max_p:
            max_p = p
            worst_col = col

    if worst_col is None or max_p < 0.05:
        break

    print("Удаляем:", worst_col, "p-value =", max_p)

    columns.remove(worst_col)


print("\nИтоговая модель")
print("Оставшиеся признаки:", columns)
print("Дисперсия ошибок:", sigma2)
print("Коэффициенты и p-value:")

for s in range(len(beta)):
    D, z, p = significance(beta, sigma2, X, s)

    if s == 0:
        name = "beta0"
    else:
        name = columns[s - 1]

    print(name, "beta =", beta[s], "p-value =", p)