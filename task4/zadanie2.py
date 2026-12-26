import numpy as np
import matplotlib.pyplot as plt
from zadanie1 import task1
from math import factorial

def task2(lam, N):
    counts =[]
    dist = []
    for i in range(N):
        m = np.random.poisson(lam)
        counts.append(m)
        time = sorted(np.random.random(m))
        for j in range(len(time)-1):
            dist.append(time[j+1]-time[j])
    return counts, dist

lam = 5
N = 10000

counts2, dist2 = task2(lam, N)

results = []

for n in [10, 50, 200]:
    counts1, dist1 = task1(lam, n, N)
    results.append((n, counts1, dist1))


fig, axes = plt.subplots(1, 2, figsize=(14, 5))


#  Количество событий

k = np.arange(0, 16)

for n, counts1, dist1 in results:
    frequencies = [counts1.count(i) / N for i in k]
    axes[0].plot(k, frequencies, marker=".", label=f"Бернулли, n={n}")

frequencies2 = [counts2.count(i) / N for i in k]

poisson = [
    np.exp(-lam) * lam**int(i) / factorial(int(i))
    for i in k
]

axes[0].plot(k, frequencies2, marker="o", label="Второй алгоритм")
axes[0].plot(k, poisson, "k--", label="Теория Пуассона")

axes[0].set_title("Количество событий")
axes[0].set_xlabel("Число событий")
axes[0].set_ylabel("Вероятность")
axes[0].legend()


# Расстояния между событиями

bins = np.linspace(0, 1, 31)

for n, counts1, dist1 in results:
    axes[1].hist(
        dist1,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.5,
        label=f"Бернулли, n={n}"
    )

axes[1].hist(
    dist2,
    bins=bins,
    density=True,
    histtype="step",
    linewidth=2,
    label="Второй алгоритм"
)

axes[1].set_title("Расстояния между событиями")
axes[1].set_xlabel("Расстояние")
axes[1].set_ylabel("Плотность")
axes[1].legend()

plt.tight_layout()
plt.show()



