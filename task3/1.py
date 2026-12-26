import numpy as np

main_X = np.random.exponential(scale=1.0, size=10000)

def mad(a):
    sort_a = sorted(a)
    b = []
    median = np.median(sort_a)
    for i in sort_a:
        b.append(abs(i - median))
    return np.median(b)

def disp(a):
    sort_a = sorted(a)
    b = []
    sred = np.mean(sort_a)
    for i in sort_a:
        b.append((i - sred)**2)
    c = sum(b)
    return 1/len(sort_a)*c

MAD_boostrap = []
DISP_boostrap = []
for i in range(1000):
    bootstrap_X = np.random.choice(main_X, size=len(main_X), replace=True)
    MAD_boostrap.append(mad(bootstrap_X))
    DISP_boostrap.append(disp(bootstrap_X))

dov_interval_MAD = [min(sorted(MAD_boostrap[25:-25])), max(sorted(MAD_boostrap[25:-25]))]
dov_interval_DISP = [min(sorted(DISP_boostrap[25:-25])), max(sorted(DISP_boostrap[25:-25]))]


mad_main = mad(main_X)
disp_main = disp(main_X)

mad_percent = (dov_interval_MAD[1] - dov_interval_MAD[0]) / mad_main * 100
disp_percent = (dov_interval_DISP[1] - dov_interval_DISP[0]) / disp_main * 100

print(f"Исходный MAD: {mad_main:.4f}")
print(f"интервал MAD: [{dov_interval_MAD[0]:.4f}; {dov_interval_MAD[1]:.4f}]")
print(f"Относительная ширина интервала MAD: {mad_percent:.2f}%")

print()

print(f"Исходная дисперсия: {disp_main:.4f}")
print(f"интервал дисперсии: [{dov_interval_DISP[0]:.4f}; {dov_interval_DISP[1]:.4f}]")
print(f"Относительная ширина интервала дисперсии: {disp_percent:.2f}%")