
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad


rng = np.random.default_rng(42)

N = 10000          # Размер выборки
N_WALKS = 2000     # Количество блужданий
N_STEPS = 10000    # Число шагов



# ЗАДАЧА 1. ГЕНЕРАТОРЫ СЛУЧАЙНЫХ ВЕЛИЧИН

def uniform_positive(size):
    u = rng.random(size)

    while np.any(u == 0):
        u[u == 0] = rng.random(np.sum(u == 0))

    return u


# +1 с вероятностью p, -1 с вероятностью 1-p
def gen_pm(size, p):
    u = rng.random(size)
    return np.where(u < p, 1, -1)


# Показательное распределение
# F(x) = 1 - exp(-lam*x)
# F^(-1)(u) = -ln(1-u)/lam
def gen_exp(size, lam):
    u = rng.random(size)
    return -np.log(1 - u) / lam


# Стандартное нормальное распределение
# Преобразование Бокса-Мюллера
def gen_normal(size):
    u = uniform_positive(size)
    v = rng.random(size)

    return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


# Распределение Парето
# F(x) = 1 - x^(-3/2)
# F^(-1)(u) = (1-u)^(-2/3)
def gen_pareto(size):
    u = rng.random(size)
    return (1 - u) ** (-2 / 3)


# Распределение Коши
# F(x) = 1/2 + arctan(x)/pi
# F^(-1)(u) = tan(pi*(u-1/2))
def gen_cauchy(size):
    u = uniform_positive(size)
    return np.tan(np.pi * (u - 0.5))


# Функция для сравнения гистограммы с плотностью
def draw_hist(ax, values, density, left, right, title):
    edges = np.linspace(left, right, 51)
    counts, _ = np.histogram(values, bins=edges)

    width = edges[1] - edges[0]

    # Нормировка на всю выборку
    heights = counts / (len(values) * width)

    ax.bar(
        edges[:-1], heights,
        width=width, align="edge",
        alpha=0.5, label="Выборка"
    )

    x = np.linspace(left, right, 500)
    ax.plot(x, density(x), label="Теория")

    ax.set_title(title)
    ax.legend()


# Генерируем выборки
p = 0.7
lam = 2

x_pm = gen_pm(N, p)
x_exp = gen_exp(N, lam)
x_normal = gen_normal(N)
x_pareto = gen_pareto(N)
x_cauchy = gen_cauchy(N)

normal_pdf = lambda x: np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))

# Дискретное распределение
axes[0, 0].bar(
    [-1.15, 0.85],
    [np.mean(x_pm == -1), np.mean(x_pm == 1)],
    width=0.3, label="Выборка"
)
axes[0, 0].bar(
    [-0.85, 1.15],
    [1 - p, p],
    width=0.3, label="Теория"
)
axes[0, 0].set_xticks([-1, 1])
axes[0, 0].set_title("Значения -1 и +1")
axes[0, 0].legend()

draw_hist(
    axes[0, 1], x_exp,
    lambda x: lam * np.exp(-lam * x),
    0, 6, "Показательное"
)

draw_hist(
    axes[0, 2], x_normal,
    normal_pdf,
    -4, 4, "Нормальное"
)

draw_hist(
    axes[1, 0], x_pareto,
    lambda x: 3 / (2 * x**2.5),
    1, 10, "Парето"
)

draw_hist(
    axes[1, 1], x_cauchy,
    lambda x: 1 / (np.pi * (1 + x**2)),
    -10, 10, "Коши"
)

axes[1, 2].axis("off")

plt.tight_layout()
plt.show()



# ЗАДАЧА 2. МЕТОД ПРИНЯТИЯ-ОТВЕРЖЕНИЯ


# Плотность:
# f(x) = (1 + x + sin^2(3*pi*x)) / 2,  0 < x < 1
#
# Интеграл плотности равен 1.
# Так как 0 < x < 1 и 0 <= sin^2 <= 1,
# получаем 0 <= f(x) <= 1.5.


def density_f(x):
    f = (1 + x + np.sin(3 * np.pi * x)**2) / 2
    return np.where((x > 0) & (x < 1), f, 0)


def gen_f(size):
    if isinstance(size, int):
        shape = (size,)
    else:
        shape = size

    n = int(np.prod(shape))
    result = np.empty(n)
    count = 0

    while count < n:
        # Генерируем точки в прямоугольнике
        u = rng.random(2 * (n - count))
        v = 1.5 * rng.random(len(u))

        # Оставляем точки под графиком плотности
        accepted = u[v <= density_f(u)]

        take = min(len(accepted), n - count)
        result[count:count + take] = accepted[:take]

        count += take

    return result.reshape(shape)


# Проверяем интеграл плотности
integral = quad(density_f, 0, 1)[0]

print("\nЗАДАЧА 2")
print("Интеграл плотности:", integral)

# Проверяем долю принятых точек
u = rng.random(30000)
v = 1.5 * rng.random(30000)

accepted = v <= density_f(u)

print("Теоретическая доля принятых:", 2 / 3)
print("Выборочная доля принятых:", np.mean(accepted))

# Генерируем выборку нужного распределения
x_f = gen_f(N)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Показываем первые 400 пробных точек
u_small = u[:400]
v_small = v[:400]
mask = accepted[:400]

axes[0].scatter(
    u_small[mask], v_small[mask],
    s=12, label="Приняты"
)

axes[0].scatter(
    u_small[~mask], v_small[~mask],
    s=12, label="Отброшены"
)

x = np.linspace(0, 1, 500)

axes[0].plot(x, density_f(x), color="black")
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1.5)
axes[0].set_title("Метод принятия-отвержения")
axes[0].legend()

draw_hist(
    axes[1], x_f, density_f,
    0, 1, "Гистограмма и плотность"
)

plt.tight_layout()
plt.show()



# ЗАДАЧА 3. СЛУЧАЙНЫЕ БЛУЖДАНИЯ

# Генератор шагов выбранного распределения
def generate_steps(kind, size):
    if kind == "pm05":
        return gen_pm(size, 0.5)

    if kind == "pm055":
        return gen_pm(size, 0.55)

    if kind == "exp":
        return gen_exp(size, 1)

    if kind == "normal":
        return gen_normal(size)

    if kind == "f":
        return gen_f(size)

    if kind == "pareto":
        return gen_pareto(size)

    if kind == "cauchy":
        return gen_cauchy(size)

    raise ValueError("Неизвестное распределение")


# Создание N блужданий по n шагов
def simulate_walk(kind, n, N):
    steps = generate_steps(kind, (N, n))

    paths = np.column_stack((
        np.zeros(N),
        np.cumsum(steps, axis=1)
    ))

    return paths


# Математическое ожидание и дисперсия шагов из задачи 2
mu_f = quad(lambda x: x * density_f(x), 0, 1)[0]

second_f = quad(lambda x: x**2 * density_f(x), 0, 1)[0]
var_f = second_f - mu_f**2

print("\nЗАДАЧА 3")
print("Матожидание шага из задачи 2:", mu_f)
print("Дисперсия шага из задачи 2:", var_f)

# Название, генератор, матожидание шага, дисперсия шага
cases = [
    ("Шаги ±1, p=0.5", "pm05", 0, 1),
    ("Шаги ±1, p=0.55", "pm055", 0.1, 0.99),
    ("Показательные шаги", "exp", 1, 1),
    ("Нормальные шаги", "normal", 0, 1),
    ("Шаги из задачи 2", "f", mu_f, var_f)
]

k = np.arange(N_STEPS + 1)

for title, kind, mu, var in cases:

    sums = np.zeros(N_STEPS + 1)
    sums_sq = np.zeros(N_STEPS + 1)

    first_paths = None

    # Обрабатываем по 100 блужданий для экономии памяти
    for start in range(0, N_WALKS, 100):

        batch = min(100, N_WALKS - start)

        paths = simulate_walk(kind, N_STEPS, batch)

        # Первые 12 траекторий для графика
        if first_paths is None:
            first_paths = paths[:12].copy()

        sums += np.sum(paths, axis=0)
        sums_sq += np.sum(paths**2, axis=0)

    # Выборочное среднее положение
    mean_path = sums / N_WALKS

    # Выборочная дисперсия и стандартное отклонение
    sample_var = (
        sums_sq - N_WALKS * mean_path**2
    ) / (N_WALKS - 1)

    sample_std = np.sqrt(np.maximum(sample_var, 0))

    # Теоретические характеристики
    theory_mean = k * mu
    theory_std = np.sqrt(k * var)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Первый график: траектории и среднее
    for path in first_paths:
        axes[0].plot(k, path, alpha=0.5)

    axes[0].plot(
        k, theory_mean, color="black",
        label="Теоретическое среднее"
    )

    axes[0].plot(
        k, mean_path, color="red",
        label="Выборочное среднее"
    )

    axes[0].set_title(title)
    axes[0].set_xlabel("Номер шага")
    axes[0].legend()

    # Второй график: стандартное отклонение
    axes[1].plot(k, sample_std, label="Выборочное")
    axes[1].plot(k, theory_std, label="Теоретическое")

    axes[1].set_title("Стандартное отклонение")
    axes[1].set_xlabel("Номер шага")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # Сравнение при 100 и 10000 шагах
    print("\n", title)

    for n in [100, 10000]:
        print(f"n = {n}")

        print(
            f"Среднее: теория = {n * mu:.3f}, "
            f"выборка = {mean_path[n]:.3f}"
        )

        print(
            f"СКО: теория = {np.sqrt(n * var):.3f}, "
            f"выборка = {sample_std[n]:.3f}"
        )

    # Центрирование показательных шагов
    if kind == "exp":

        plt.figure(figsize=(10, 5))

        for path in first_paths:
            plt.plot(k, path - k, alpha=0.5)

        plt.plot(
            k, mean_path - k,
            color="red", label="Выборочное среднее"
        )

        plt.axhline(
            0, color="black", label="Теоретическое среднее"
        )

        plt.title("Показательные шаги после вычитания 1")
        plt.xlabel("Номер шага")
        plt.legend()
        plt.show()

        print("\nПосле центрирования:")
        print("Матожидание шага = 0")
        print("Дисперсия шага = 1")
        print("Стандартное отклонение не изменилось")

print("\nПри увеличении числа шагов в 100 раз:")
print("Среднее увеличивается в 100 раз, если mu != 0.")
print("Стандартное отклонение увеличивается в 10 раз.")



# 4. ЦЕНТРАЛЬНАЯ ПРЕДЕЛЬНАЯ ТЕОРЕМА


# eta = (S_n - n*mu) / sqrt(n*var)
def generate_eta(n, N, kind):
    steps = generate_steps(kind, (N, n))

    if kind == "f":
        mu = mu_f
        var = var_f
    elif kind == "normal":
        mu = 0
        var = 1
    else:
        raise ValueError("Для этого распределения параметры не заданы")

    sums = np.sum(steps, axis=1)

    return (sums - n * mu) / np.sqrt(n * var)


print("\nЗАДАЧА 4")

# Меняем число шагов n, оставляя N одинаковым
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, n in zip(axes.flat, [1, 2, 10, 100]):

    eta = generate_eta(n, N_WALKS, "f")

    draw_hist(
        ax, eta, normal_pdf,
        -4, 4, f"n = {n}, N = {N_WALKS}"
    )

    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 0.7)

plt.tight_layout()
plt.show()


# Теперь фиксируем n и увеличиваем N
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, count in zip(axes, [2000, 10000]):

    eta = generate_eta(10, count, "f")

    draw_hist(
        ax, eta, normal_pdf,
        -4, 4, f"n = 10, N = {count}"
    )

    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 0.7)

plt.tight_layout()
plt.show()


# Нормальные шаги уже при n = 1
eta_normal = generate_eta(1, N_WALKS, "normal")

fig, ax = plt.subplots(figsize=(8, 5))

draw_hist(
    ax, eta_normal, normal_pdf,
    -4, 4, "Нормальные шаги, n = 1"
)

plt.show()

print("Увеличение n улучшает нормальное приближение.")
print("Увеличение N уменьшает шум гистограммы.")
print("Для нормальных шагов сумма нормальна при любом n.")



# 5. БЛУЖДАНИЯ С ТЯЖЁЛЫМИ ХВОСТАМИ

print("\nЗАДАЧА 5")

heavy_cases = [
    ("Нормальные шаги", "normal"),
    ("Шаги Парето", "pareto"),
    ("Шаги Коши", "cauchy")
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (title, kind) in zip(axes, heavy_cases):

    paths = simulate_walk(kind, N_STEPS, 12)

    for path in paths:
        ax.plot(k, path, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel("Номер шага")

plt.tight_layout()
plt.show()

print("\nРаспределение Парето:")
print("Матожидание шага = 3")
print("Второй момент бесконечен, конечной дисперсии нет")
print("E(S_k) = 3k")
print("Формула для конечной дисперсии неприменима")

print("\nРаспределение Коши:")
print("Матожидание и дисперсия не существуют")
print("Формулы для среднего и дисперсии S_k неприменимы")

print("\nРедкие большие шаги вызывают резкие скачки траекторий.")
