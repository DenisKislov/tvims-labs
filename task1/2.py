import random
import matplotlib.pyplot as plt

L = 25
TRIALS = 50

def check_percolation(grid):
    stack = []
    visited = set()

    for j in range(L):
        if grid[0][j] == 1:
            stack.append((0, j))
            visited.add((0, j))

    while len(stack) > 0:
        x, y = stack.pop()
        if x == L - 1:
            return True

        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nx = x + dx
            ny = y + dy

            if 0 <= nx < L and 0 <= ny < L:
                if grid[nx][ny] == 1 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    stack.append((nx, ny))
    return False


p_list = []
probs = []

p = 0.0
while p <= 1.01:
    success = 0

    for _ in range(TRIALS):
        grid = []
        for i in range(L):
            row = []
            for j in range(L):
                if random.random() < p:
                    row.append(1)
                else:
                    row.append(0)
            grid.append(row)

        if check_percolation(grid):
            success += 1

    p_list.append(p)
    probs.append(success / TRIALS)
    p += 0.05


plt.plot(p_list, probs, marker="o")
plt.title("Вероятность перколяции")
plt.xlabel("p")
plt.ylabel("P(p)")
plt.grid(True)
plt.show()