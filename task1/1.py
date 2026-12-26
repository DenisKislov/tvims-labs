import random
import math
import matplotlib.pyplot as plt

SEED = 67
random.seed(SEED)


n = 10000000
rad = 0.5
count_in_circle = 0
count_not_in_circle = 0

errors = []
steps = []

for i in range(1, n+1):
    error = 0
    x = random.uniform(0, 1)
    y = random.uniform(0, 1)

    dist_kv = (0.5 - x)**2 + (0.5 -y)**2
    if dist_kv < rad**2:
        count_in_circle += 1

    if  i%1 == 0:
        a = count_in_circle / i
        answer = a * 4
        error = abs(math.pi - answer)
        steps.append(i)
        errors.append(error)

plt.figure(figsize=(10, 5))
plt.plot(steps, errors, color="blue", linewidth=1)
plt.title("Сходимость ошибки")
plt.xlabel("Количество испытаний (N)")
plt.ylabel("Ошибка")
plt.grid(True, linestyle=":", alpha=0.6)
plt.xscale("log")
plt.yscale("log")
plt.show()


