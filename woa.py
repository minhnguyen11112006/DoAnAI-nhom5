"""
Giải thuật tối ưu hóa cá voi (WOA) nhị phân
cho bài toán Knapsack 0/1.

Phụ trách: Phát.
"""

import numpy as np

from knapsack import (
    validate_instance,
    removal_order,
    repair,
    fitness,
)

__all__ = ["run_woa"]


def initialize_population(pop_size, n, rng):
    """Khởi tạo quần thể cá voi trong không gian thực [-1, 1]."""
    return rng.uniform(-1.0, 1.0, size=(pop_size, n))


def binarize(position, rng):
    """Chuyển vị trí thực thành nghiệm nhị phân bằng sigmoid."""
    probability = 1.0 / (
        1.0 + np.exp(-np.clip(position, -6.0, 6.0))
    )

    return (
        rng.random(np.shape(position)) < probability
    ).astype(np.int8)


def encircle(position, best_position, A, C):
    """Cơ chế bao vây con mồi."""
    D = np.abs(C * best_position - position)

    return best_position - A * D


def spiral(position, best_position, b, l):
    """Cơ chế tấn công con mồi theo quỹ đạo xoắn ốc."""
    D = np.abs(best_position - position)

    return (
        D * np.exp(b * l) * np.cos(2 * np.pi * l)
        + best_position
    )


def search_prey(position, random_position, A, C):
    """Cơ chế tìm kiếm con mồi dựa trên cá voi ngẫu nhiên."""
    D = np.abs(C * random_position - position)

    return random_position - A * D


def update_position(position, best_position, population, a, b, rng):
    """Lựa chọn cơ chế và cập nhật vị trí cá voi."""
    r = rng.random()

    A = 2 * a * r - a
    C = 2 * r

    p = rng.random()

    if p < 0.5:
        if abs(A) < 1:
            # Bao vây cá voi tốt nhất
            updated = encircle(
                position, best_position, A, C
            )
        else:
            # Tìm kiếm dựa trên cá voi ngẫu nhiên
            random_position = population[
                rng.integers(len(population))
            ]

            updated = search_prey(
                position, random_position, A, C
            )
    else:
        # Tấn công theo quỹ đạo xoắn ốc
        l = rng.uniform(-1, 1)

        updated = spiral(
            position, best_position, b, l
        )

    # Giới hạn vị trí để tránh sigmoid bão hòa quá mức
    return np.clip(updated, -6.0, 6.0)


def run_woa(
    values,
    weights,
    capacity,
    pop_size=50,
    max_iter=100,
    b=1.0,
    seed=None,
):
    """
    Chạy WOA để giải bài toán Knapsack 0/1.

    Trả về:
        best_x: Nghiệm nhị phân tốt nhất.
        best_value: Tổng giá trị của nghiệm tốt nhất.
        history: Lịch sử giá trị tốt nhất qua các vòng lặp.
    """

    # 1. Kiểm tra dữ liệu đầu vào
    values, weights, capacity = validate_instance(
        values, weights, capacity
    )

    for name, number in [
        ("pop_size", pop_size),
        ("max_iter", max_iter),
    ]:
        if (
            isinstance(number, (bool, np.bool_))
            or not isinstance(number, (int, np.integer))
            or number < 1
        ):
            raise ValueError(
                f"{name} phải là số nguyên dương."
            )

    b = float(b)

    if not np.isfinite(b) or b < 0 or b > 100:
        raise ValueError("b phải nằm trong [0, 100].")

    # 2. Khởi tạo bộ sinh số ngẫu nhiên
    rng = np.random.default_rng(seed)

    n = len(values)

    # Tính trước thứ tự loại bỏ vật khi repair
    order = removal_order(values, weights)

    # 3. Khởi tạo quần thể
    population = initialize_population(pop_size, n, rng)

    best_x = np.zeros(n, dtype=np.int8)
    best_value = -1
    best_position = population[0].copy()

    history = []

    # 4. Đánh giá quần thể
    def evaluate_population(positions):
        nonlocal best_x, best_value, best_position

        for position in positions:

            # Chuyển từ không gian thực sang nhị phân
            x = binarize(position, rng)

            # Sửa nghiệm vượt sức chứa
            x = repair(
                x, values, weights, capacity,
                order=order
            )

            # Tính độ thích nghi
            value = fitness(
                x, values, weights, capacity,
                order=order
            )

            # Cập nhật nghiệm tốt nhất
            if value > best_value:
                best_x = x.copy()
                best_value = int(value)
                best_position = position.copy()

    evaluate_population(population)

    # 5. Vòng lặp tối ưu hóa
    for t in range(max_iter):

        # Tham số a giảm tuyến tính từ 2 về 0
        if max_iter > 1:
            a = 2.0 * (1.0 - t / (max_iter - 1))
        else:
            a = 0.0

        # Cập nhật đồng bộ vị trí các cá voi
        population = np.array([
            update_position(
                position,
                best_position,
                population,
                a,
                b,
                rng,
            )
            for position in population
        ])

        # Đánh giá quần thể mới
        evaluate_population(population)

        # Lưu lịch sử hội tụ
        history.append(best_value)

    # 6. Trả về kết quả
    return best_x, best_value, history


if __name__ == "__main__":

    # Ví dụ 5 vật của nhóm
    values = [60, 100, 120, 45, 50]
    weights = [10, 20, 30, 15, 25]
    capacity = 50

    best_x, best_value, history = run_woa(
        values,
        weights,
        capacity,
        pop_size=50,
        max_iter=100,
        b=1.0,
        seed=42,
    )

    total_weight = int(np.dot(best_x, weights))

    print("========== KET QUA WOA ==========")
    print("Nghiem tot nhat:", best_x.tolist())
    print("Tong gia tri:", best_value)
    print("Tong trong luong:", total_weight)
    print("Suc chua:", capacity)
    print("So vong lap:", len(history))

    assert best_value == 220
    assert best_x.tolist() == [0, 1, 1, 0, 0]
    assert total_weight <= capacity
    assert len(history) == 100

    assert all(
        a <= b for a, b in zip(history, history[1:])
    )

    print("[OK] WOA da vuot qua kiem thu co ban.")
