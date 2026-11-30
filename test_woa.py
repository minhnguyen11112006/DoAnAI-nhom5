"""
Kiểm thử thuật toán WOA cho bài toán Knapsack 0/1.
Phụ trách: Phát.
"""

import numpy as np

from itertools import product
from woa import run_woa
from knapsack import is_feasible, total_value


values = [60, 100, 120, 45, 50]
weights = [10, 20, 30, 15, 25]
capacity = 50


# TEST 1: Kiem thu 30 seed
print("\n=== TEST 1: KIEM THU 30 SEED ===")

results = []

for seed in range(30):
    best_x, best_value, history = run_woa(
        values,
        weights,
        capacity,
        seed=seed
    )

    assert best_value == 220
    assert best_x.tolist() == [0, 1, 1, 0, 0]
    assert is_feasible(best_x, weights, capacity)

    results.append(best_value)

    print(f"Seed {seed:02d}: {best_value} - PASS")

print("Best:", max(results))
print("Mean:", np.mean(results))
print("Worst:", min(results))
print("Std:", np.std(results))
print("[PASS] 30/30 seed dat nghiem toi uu")


# TEST 2: Kiem tra dinh dang dau ra
print("\n=== TEST 2: DINH DANG DAU RA ===")

x, value, history = run_woa(
    values, weights, capacity, seed=42
)

assert isinstance(x, np.ndarray)
assert x.shape == (5,)
assert set(np.unique(x)) <= {0, 1}
assert isinstance(value, int)
assert isinstance(history, list)
assert len(history) == 100
assert all(isinstance(h, int) for h in history)
assert history[-1] == value
assert total_value(x, values) == value

print("[PASS] Dau ra dung chuan cua nhom")


# TEST 3: Kiem tra tinh tai lap
print("\n=== TEST 3: TINH TAI LAP ===")

r1 = run_woa(values, weights, capacity, seed=42)
r2 = run_woa(values, weights, capacity, seed=42)

assert np.array_equal(r1[0], r2[0])
assert r1[1] == r2[1]
assert r1[2] == r2[2]

print("[PASS] Cung seed cho cung ket qua")


# TEST 4: Kiem tra bai toan lon hon
print("\n=== TEST 4: BAI TOAN 100 VAT ===")

rng = np.random.default_rng(100)

v = rng.integers(10, 100, size=100)
w = rng.integers(10, 100, size=100)

W = int(w.sum() * 0.25)

x, value, history = run_woa(
    v, w, W,
    pop_size=50,
    max_iter=100,
    seed=42
)

assert is_feasible(x, w, W)
assert total_value(x, v) == value
assert len(history) == 100
assert history[-1] == value

assert all(
    a <= b for a, b in zip(history, history[1:])
)

print("Gia tri tot nhat:", value)
print("Trong luong:", int(np.dot(x, w)))
print("Suc chua:", W)
print("History dau:", history[0])
print("History cuoi:", history[-1])
print("[PASS] Nghiem kha thi, history khong giam")


# TEST 5: Kiem tra cac truong hop bien
print("\n=== TEST 5: TRUONG HOP BIEN ===")

cases = [
    ([10], [5], 5),
    ([10], [5], 0),
    ([10, 20], [5, 10], 15),
    ([10, 20], [5, 10], 1),
    ([10, 20], [0, 0], 0),
]

for v, w, W in cases:

    x, value, history = run_woa(
        v, w, W, seed=42
    )

    assert is_feasible(x, w, W)
    assert total_value(x, v) == value

    optimum = max(
        int(np.dot(v, bits))
        for bits in product((0, 1), repeat=len(v))
        if int(np.dot(w, bits)) <= W
    )

    assert value == optimum

    print(f"W={W}, value={value}: PASS")

print("[PASS] Tat ca truong hop bien")


# TEST 6: Kiem tra tham so khong hop le
print("\n=== TEST 6: THAM SO KHONG HOP LE ===")

invalid_params = [
    {"pop_size": 0},
    {"pop_size": 2.5},
    {"max_iter": 0},
    {"max_iter": -1},
    {"b": -1},
    {"b": float("nan")},
]

for params in invalid_params:
    try:
        run_woa(
            values,
            weights,
            capacity,
            **params
        )
    except ValueError:
        print(f"{params}: PASS")
    else:
        raise AssertionError(
            f"Khong phat hien tham so sai: {params}"
        )

print("[PASS] Phat hien tham so khong hop le")


# TEST 7: Kiem tra khong sua du lieu goc
print("\n=== TEST 7: BAO TOAN DU LIEU GOC ===")

v_original = values.copy()
w_original = weights.copy()

run_woa(values, weights, capacity, seed=42)

assert values == v_original
assert weights == w_original

print("[PASS] Khong thay doi du lieu dau vao")


print("\n" + "=" * 45)
print("ALL TESTS PASSED - WOA")
print("=" * 45)
