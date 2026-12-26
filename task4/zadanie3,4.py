import math
import random
import numpy as np
import matplotlib.pyplot as plt
from zadanie1 import task1
from zadanie2 import task2

def task3(lam):
    t = 0
    sobitia = []
    pervoe = 0;
    while t<=1:
        U = random.random()
        W = -(math.log(1-U)/lam)
        if pervoe ==0:
            pervoe = pervoe + W
        t = t + W
        if t > 1:
            break
        else:
            sobitia.append(t)
    return sobitia, pervoe

def task4(lam, N):
    counts = []
    dist = []
    pervie = []
    for i in range(N):
        x, pervoe = task3(lam)
        counts.append(len(x))
        pervie.append(pervoe)
        for j in range(len(x)-1):
            dist.append(x[j+1] - x[j])
    return counts, dist, pervie

def compare(lam, settings, title):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(title, fontsize=15)

    for j, (n, N) in enumerate(settings):

        counts1, dist1 = task1(lam, n, N)
        counts2, dist2 = task2(lam, N)
        counts3, dist3, pervie = task4(lam, N)

        # График количества событий

        k_max = max(15, max(counts1), max(counts2), max(counts3))
        k = np.arange(k_max + 1)

        f1 = [counts1.count(i) / N for i in k]
        f2 = [counts2.count(i) / N for i in k]
        f3 = [counts3.count(i) / N for i in k]

        poisson = [
            np.exp(-lam) * lam**int(i) / math.factorial(int(i))
            for i in k
        ]

        ax = axes[0, j]

        ax.plot(k, f1, label="Бернулли")
        ax.plot(k, f2, label="Равномерные точки")
        ax.plot(k, f3, label="Времена ожидания")
        ax.plot(k, poisson, "k--", label="Теория Пуассона")

        ax.set_title(f"Количество событий: n={n}, N={N}")
        ax.set_xlabel("Количество событий")
        ax.set_ylabel("Вероятность")
        ax.legend(fontsize=8)

        # График расстояний

        ax = axes[1, j]
        bins = np.linspace(0, 1, 31)

        ax.hist(dist1, bins=bins, density=True,
                histtype="step", label="Бернулли")

        ax.hist(dist2, bins=bins, density=True,
                histtype="step", label="Равномерные точки")

        ax.hist(dist3, bins=bins, density=True,
                histtype="step", label="Времена ожидания")

        ax.set_title(f"Расстояния: n={n}, N={N}")
        ax.set_xlabel("Расстояние")
        ax.set_ylabel("Плотность")
        ax.legend(fontsize=8)

        print(f"\nn={n}, N={N}")
        print("Бернулли:", round(np.mean(counts1), 3))
        print("Равномерные точки:", round(np.mean(counts2), 3))
        print("Времена ожидания:", round(np.mean(counts3), 3))

    plt.tight_layout()


lam = 5
compare(
    lam,
    [(10, 10000), (50, 10000), (200, 10000)],
    "Эксперимент 1: увеличение n"
)
compare(
    lam,
    [(10, 100), (10, 1000), (10, 10000)],
    "Эксперимент 2: увеличение N"
)

plt.show()

lam = 5
N = 10000

counts, dist, pervie = task4(lam, N)

# Строим гистограмму первых времён ожидания
plt.figure(figsize=(9, 5))

plt.hist(
    pervie,
    bins=50,
    density=True,
    alpha=0.6,
    edgecolor="black",
    label="Моделирование"
)

# Теоретическая плотность показательного распределения
t = np.linspace(0, max(pervie), 500)
f = lam * np.exp(-lam * t)

plt.plot(t, f, "r-", linewidth=2, label="Теория")

plt.title("Распределение первого времени ожидания")
plt.xlabel("Время ожидания")
plt.ylabel("Плотность")
plt.legend()
plt.grid(alpha=0.3)

# Проверяем среднее
print("\nДополнительное исследование")
print("Выборочное среднее:", np.mean(pervie))
print("Теоретическое среднее:", 1 / lam)

plt.tight_layout()