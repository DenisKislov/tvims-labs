import random
import numpy as np

import matplotlib.pyplot as plt
from math import factorial

def task1(lam, n, N):
    p = min(lam/n, 1)
    counts = []
    dist = []
    for i in range (N):
        arr_1 = []
        arr_2 = []
        local_counts = 0
        for j in range(n):
            x = random.random()
            arr_1.append(x)
        for j in range(n):
            if arr_1[j]>p:
                flag = False
                arr_2.append(flag)
            else:
                flag = True
                arr_2.append(flag)
        for j in range(n):
            if arr_2[j] == True:
                local_counts += 1
        counts.append(local_counts)

        arr_yacheiki_uspeha = []
        for j in range(n):
            if arr_2[j] == True:
                arr_yacheiki_uspeha.append((j+1)/n)
        for k in range(counts[i]-1):
            dist.append(arr_yacheiki_uspeha[k+1]-arr_yacheiki_uspeha[k])
    return counts, dist


lam = 5
n = 10
N = 10000
counts, dist = task1(lam, n, N)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))


k = np.arange(0, max(counts) + 1)

chastota = []
for i in k:
    frequency = counts.count(i) / N
    chastota.append(frequency)

poisson = []
for i in k:
    x = np.exp(-lam) * lam ** int(i) / factorial(int(i))
    poisson.append(x)

axes[0].bar(k, chastota, alpha=0.6, label="Моделирование")
axes[0].plot(k, poisson, "ro-", label="Теория Пуассона")

axes[0].set_title("Количество событий")
axes[0].set_xlabel("Число событий")
axes[0].set_ylabel("Вероятность")
axes[0].legend()
#--------
if len(dist) > 0:
    axes[1].hist(dist, bins=20, density=True, edgecolor="black")

axes[1].set_title("Расстояния между событиями")
axes[1].set_xlabel("Расстояние")
axes[1].set_ylabel("Плотность")

plt.tight_layout()
plt.show()
