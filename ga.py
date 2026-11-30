"""Giải thuật di truyền (GA) cho bài toán Knapsack 0/1.

Mỗi bước của GA là một hàm riêng, để báo cáo (mục 2.2) đối chiếu từng bước với
đúng một hàm trong code:

    init_population()        khởi tạo quần thể
    evaluate_population()    tính độ thích nghi (có repair) cho cả quần thể
    selection()              chọn lọc tournament
    crossover()              lai ghép một điểm
    mutation()               đột biến bit-flip
    elitism()                giữ lại cá thể ưu tú
    should_stop()            điều kiện dừng
    run_ga()                 vòng lặp chính, ghép các hàm trên

Theo các quy ước chung:
    - Dùng chung evaluate()/repair()/removal_order() của knapsack.py, không tự
      viết lại cách xử lý ràng buộc.
    - Dùng rng = np.random.default_rng(seed) và truyền rng vào các hàm con,
      không gọi random toàn cục: cùng seed thì cùng kết quả.
    - Không in ra màn hình; thông tin chỉ nằm ở giá trị trả về.
    - Mỗi thế hệ đánh giá đúng pop_size nghiệm, bằng WOA, nên so sánh công bằng.

Phụ trách: Nghi.
"""
import numpy as np

from knapsack import evaluate, removal_order, validate_instance

__all__ = [
    "init_population",
    "evaluate_population",
    "selection",
    "crossover",
    "mutation",
    "elitism",
    "should_stop",
    "run_ga",
]


def init_population(pop_size, n, rng):
    """Khởi tạo quần thể ngẫu nhiên: mỗi gen là 0 hoặc 1 với xác suất 0,5.

    Quần thể chưa được repair; run_ga() gọi evaluate_population() ngay sau đó
    để sửa các nhiễm sắc thể vượt sức chứa.

    Tham số:
        pop_size: số nhiễm sắc thể.
        n: số vật (độ dài nhiễm sắc thể).
        rng: np.random.Generator.

    Trả về:
        np.ndarray (pop_size, n) dtype int8 chứa 0/1.
    """
    return rng.integers(0, 2, size=(pop_size, n), dtype=np.int8)


def evaluate_population(pop, values, weights, capacity, order=None):
    """Tính độ thích nghi cho từng nhiễm sắc thể, repair các cá thể vi phạm.

    Gọi evaluate() của knapsack.py trên từng hàng. Nhiễm sắc thể sau repair
    được ghi trở lại quần thể (nghiệm luôn khả thi), nên các bước lai ghép và
    đột biến sau đó luôn xuất phát từ nghiệm khả thi.

    Tham số:
        pop: np.ndarray (N, n) chứa 0/1.
        order: thứ tự gỡ vật tính trước bằng removal_order(), để None thì tự tính.

    Trả về:
        (pop_feasible, fit): pop_feasible (N, n) dtype int8 khả thi, fit (N,)
        dtype int64 là tổng giá trị của từng nhiễm sắc thể.
    """
    if order is None:
        order = removal_order(values, weights)
    pop_feasible = np.empty_like(pop, dtype=np.int8)
    fit = np.empty(len(pop), dtype=np.int64)
    for i, chromosome in enumerate(pop):
        pop_feasible[i], fit[i] = evaluate(
            chromosome, values, weights, capacity, order=order
        )
    return pop_feasible, fit


def selection(pop, fit, rng, k=3, n_select=None):
    """Chọn lọc tournament kích thước k.

    Mỗi lượt: bốc ngẫu nhiên k cá thể (có hoàn lại), cá thể có độ thích nghi
    cao nhất thắng và được chọn làm cha mẹ. Khi hòa, cá thể bốc trước thắng.
    Áp lực chọn lọc tăng theo k; k = 3 là mức vừa phải cho quần thể 50.

    Tham số:
        pop: np.ndarray (N, n).
        fit: np.ndarray (N,) độ thích nghi của pop.
        k: kích thước giải đấu (>= 1).
        n_select: số cha mẹ cần chọn, mặc định bằng N.

    Trả về:
        np.ndarray (n_select, n): bản sao các cha mẹ được chọn.
    """
    if k < 1:
        raise ValueError("Kích thước tournament k phải >= 1.")
    n_pop = len(pop)
    if n_select is None:
        n_select = n_pop
    contenders = rng.integers(0, n_pop, size=(n_select, k))
    winners = contenders[np.arange(n_select), np.argmax(fit[contenders], axis=1)]
    return pop[winners].copy()


def crossover(parents, pc, rng):
    """Lai ghép một điểm cắt, ghép cặp theo thứ tự: (0,1), (2,3), ...

    Mỗi cặp được lai với xác suất pc: chọn điểm cắt c ngẫu nhiên trong
    1..n-1, hai con hoán đổi phần đuôi (từ vị trí c). Với xác suất 1 - pc, hai
    con là bản sao của cha mẹ. Nếu số cha mẹ lẻ, cá thể cuối được giữ nguyên.
    Khi n < 2 không có điểm cắt hợp lệ nên không lai.

    Tham số:
        parents: np.ndarray (N, n) từ selection().
        pc: xác suất lai ghép mỗi cặp, trong [0, 1].

    Trả về:
        np.ndarray (N, n) các con, không sửa vào parents.
    """
    children = parents.copy()
    n_pop, n = children.shape
    if n < 2:
        return children
    for i in range(0, n_pop - 1, 2):
        if rng.random() < pc:
            cut = int(rng.integers(1, n))
            children[i, cut:] = parents[i + 1, cut:]
            children[i + 1, cut:] = parents[i, cut:]
    return children


def mutation(pop, pm, rng):
    """Đột biến bit-flip: mỗi gen đảo 0 <-> 1 độc lập với xác suất pm.

    Tham số:
        pop: np.ndarray (N, n) chứa 0/1.
        pm: xác suất đột biến mỗi gen, trong [0, 1].

    Trả về:
        np.ndarray (N, n) dtype int8, không sửa vào pop.
    """
    flip = rng.random(pop.shape) < pm
    return np.where(flip, 1 - pop, pop).astype(np.int8)


def elitism(old_pop, old_fit, new_pop, new_fit, n_elite=1):
    """Elitism: n_elite cá thể tốt nhất của thế hệ cũ thay cho n_elite cá thể
    kém nhất của thế hệ mới, nhưng chỉ khi cá thể cũ **thực sự tốt hơn** (độ
    thích nghi lớn hơn hẳn) cá thể mới bị thay.

    Ghép cặp: ưu tú tốt nhất với con kém nhất, ưu tú thứ hai với con kém thứ
    hai, ... Điều kiện chặt (>) tránh thay một con tốt bằng một cha kém hơn khi
    cả thế hệ mới đều vượt ưu tú cũ, và khi hòa thì giữ con mới để không giảm đa
    dạng. Nhờ vậy giá trị tốt nhất của quần thể không bao giờ giảm.

    Khi hòa ở khâu xếp hạng, ưu tiên cá thể có chỉ số nhỏ hơn để tất định.

    Tham số:
        old_pop, old_fit: thế hệ cũ và độ thích nghi của nó.
        new_pop, new_fit: thế hệ mới (đã evaluate_population) và độ thích nghi.
        n_elite: số cá thể ưu tú xét giữ lại; 0 là tắt elitism.

    Trả về:
        (pop, fit): bản sao của thế hệ mới sau khi chèn các cá thể ưu tú.
    """
    new_pop = new_pop.copy()
    new_fit = new_fit.copy()
    n_elite = min(n_elite, len(old_pop), len(new_pop))
    if n_elite > 0:
        elite = np.argsort(-old_fit, kind="stable")[:n_elite]
        worst = np.argsort(new_fit, kind="stable")[:n_elite]
        replace = old_fit[elite] > new_fit[worst]
        new_pop[worst[replace]] = old_pop[elite[replace]]
        new_fit[worst[replace]] = old_fit[elite[replace]]
    return new_pop, new_fit


def should_stop(t, max_iter, stall=0, max_stall=None):
    """Điều kiện dừng: hết max_iter thế hệ, hoặc (nếu bật) best không cải thiện
    suốt max_stall thế hệ liên tiếp.

    Tham số:
        t: số thế hệ đã chạy xong.
        max_iter: số thế hệ tối đa.
        stall: số thế hệ liên tiếp gần nhất mà best không tăng.
        max_stall: ngưỡng dừng sớm; None là tắt (chạy đủ max_iter, đúng yêu cầu
            "cùng chi phí tính toán" khi so sánh với WOA).

    Trả về:
        bool, True nếu nên dừng.
    """
    if t >= max_iter:
        return True
    return max_stall is not None and stall >= max_stall


def _as_int(name, value, minimum):
    """Chuẩn hóa tham số nguyên: nhận int/np.integer (hoặc float nguyên như
    50.0), từ chối số thực không nguyên (50.5), chuỗi, bool, NaN/vô cực và giá trị
    nhỏ hơn minimum. Trả về int.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} phải là số nguyên, nhận được {value!r}.")
    as_float = float(value)
    if not np.isfinite(as_float) or as_float != int(as_float):
        raise ValueError(f"{name} phải là số nguyên, nhận được {value!r}.")
    as_int = int(as_float)
    if as_int < minimum:
        raise ValueError(f"{name} phải >= {minimum}, nhận được {as_int}.")
    return as_int


def run_ga(values, weights, capacity,
           pop_size=50, max_iter=100,
           pc=0.8, pm=0.01, seed=None,
           *, tournament_k=3, n_elite=1, max_stall=None):
    """Chạy giải thuật di truyền giải Knapsack 0/1.

    Quy trình: khởi tạo -> (chọn lọc -> lai ghép -> đột biến -> đánh giá và
    repair -> elitism) lặp tới khi should_stop().

    Tham số:
        values, weights, capacity: dữ liệu bài toán (được validate_instance()).
        pop_size: kích thước quần thể, số nguyên >= 2 (50.5 bị từ chối).
        max_iter: số thế hệ tối đa, số nguyên >= 1.
        pc: xác suất lai ghép mỗi cặp, trong [0, 1].
        pm: xác suất đột biến mỗi gen, trong [0, 1].
        seed: hạt giống; cùng seed cho cùng kết quả.
        tournament_k, n_elite, max_stall: tham số phụ, chỉ dùng từ khóa. Mặc
            định (3, 1, None) là cấu hình dùng trong thực nghiệm.

    Trả về:
        best_x: np.ndarray int8 (0/1), nghiệm tốt nhất, luôn khả thi.
        best_value: int, tổng giá trị của best_x.
        history: list[int] độ dài max_iter; history[t] là giá trị tốt nhất từ
            đầu đến hết thế hệ t (không giảm). Nếu dừng sớm thì phần còn lại
            được điền bằng best_value.

    Ngoại lệ:
        ValueError nếu dữ liệu hoặc tham số không hợp lệ.
    """
    values, weights, capacity = validate_instance(values, weights, capacity)
    pop_size = _as_int("pop_size", pop_size, 2)
    max_iter = _as_int("max_iter", max_iter, 1)
    tournament_k = _as_int("tournament_k", tournament_k, 1)
    n_elite = _as_int("n_elite", n_elite, 0)
    if n_elite > pop_size:
        raise ValueError("n_elite không được lớn hơn pop_size.")
    if max_stall is not None:
        max_stall = _as_int("max_stall", max_stall, 1)
    if not 0.0 <= pc <= 1.0:
        raise ValueError("pc phải nằm trong [0, 1].")
    if not 0.0 <= pm <= 1.0:
        raise ValueError("pm phải nằm trong [0, 1].")

    rng = np.random.default_rng(seed)
    n = values.size
    order = removal_order(values, weights)  # tính một lần, dùng cho mọi repair

    pop = init_population(pop_size, n, rng)
    pop, fit = evaluate_population(pop, values, weights, capacity, order)

    best_idx = int(np.argmax(fit))
    best_x = pop[best_idx].copy()
    best_value = int(fit[best_idx])

    history = []
    stall = 0
    t = 0
    while not should_stop(t, max_iter, stall, max_stall):
        parents = selection(pop, fit, rng, k=tournament_k)
        children = crossover(parents, pc, rng)
        children = mutation(children, pm, rng)
        children, child_fit = evaluate_population(
            children, values, weights, capacity, order
        )
        pop, fit = elitism(pop, fit, children, child_fit, n_elite=n_elite)

        gen_best = int(np.argmax(fit))
        if fit[gen_best] > best_value:
            best_value = int(fit[gen_best])
            best_x = pop[gen_best].copy()
            stall = 0
        else:
            stall += 1
        history.append(best_value)
        t += 1

    history.extend([best_value] * (max_iter - len(history)))
    return best_x, best_value, history


if __name__ == "__main__":
    # Tự kiểm tra GA. Chạy: python ga.py
    from itertools import product

    from knapsack import is_feasible, total_value, total_weight

    values = [60, 100, 120, 45, 50]
    weights = [10, 20, 30, 15, 25]
    capacity = 50

    # 1. Ví dụ 5 vật: GA phải ra 220 (vật 2 và 3), với nhiều seed khác nhau.
    for seed in range(30):
        best_x, best_value, history = run_ga(values, weights, capacity, seed=seed)
        assert best_value == 220, f"seed={seed}: GA ra {best_value}, đúng phải là 220"
        assert best_x.tolist() == [0, 1, 1, 0, 0], f"seed={seed}: x = {best_x.tolist()}"
    print("[OK] Ví dụ 5 vật: GA ra 220, x = [0,1,1,0,0] với 30 seed")

    # 2. Đầu ra đúng định dạng đã chốt.
    best_x, best_value, history = run_ga(values, weights, capacity, seed=1)
    assert isinstance(best_x, np.ndarray) and best_x.shape == (5,)
    assert isinstance(best_value, int)
    assert isinstance(history, list) and len(history) == 100
    assert all(isinstance(h, int) for h in history)
    assert is_feasible(best_x, weights, capacity)
    assert total_value(best_x, values) == best_value
    assert history[-1] == best_value
    print("[OK] Định dạng đầu ra: best_x, best_value, history đúng chuẩn")

    # 3. history không giảm (trên instance lớn hơn để có đủ biến động).
    rng_data = np.random.default_rng(0)
    n = 100
    v = rng_data.integers(10, 100, n)
    w = rng_data.integers(10, 100, n)
    W = int(w.sum() * 0.25)
    best_x, best_value, history = run_ga(v, w, W, pop_size=50, max_iter=200, seed=7)
    assert len(history) == 200
    assert all(a <= b for a, b in zip(history, history[1:])), "history bị giảm"
    assert history[-1] == best_value
    assert total_weight(best_x, w) <= W
    assert total_value(best_x, v) == best_value
    print(f"[OK] n=100: history không giảm, {history[0]} -> {history[-1]}, nghiệm khả thi")

    # 4. Tái lập: cùng seed thì cùng kết quả, khác seed thì (thường) khác đường đi.
    a = run_ga(v, w, W, seed=42)
    b = run_ga(v, w, W, seed=42)
    assert a[0].tolist() == b[0].tolist() and a[1] == b[1] and a[2] == b[2]
    print("[OK] Cùng seed cho cùng kết quả")

    # 5. Không sửa dữ liệu đầu vào.
    v_goc, w_goc = list(values), list(weights)
    run_ga(v_goc, w_goc, capacity, seed=3)
    assert v_goc == values and w_goc == weights
    print("[OK] Không làm biến dạng dữ liệu đầu vào")

    # 6. Kiểm tra từng hàm con.
    rng = np.random.default_rng(0)
    pop = init_population(20, 8, rng)
    assert pop.shape == (20, 8) and set(np.unique(pop)) <= {0, 1}

    p5 = init_population(30, 5, rng)
    p5f, f5 = evaluate_population(p5, values, weights, capacity)
    assert all(is_feasible(x, weights, capacity) for x in p5f)
    assert all(total_value(x, values) == f for x, f in zip(p5f, f5))

    parents = selection(p5f, f5, rng, k=3)
    assert parents.shape == p5f.shape
    assert selection(p5f, f5, rng, k=3, n_select=7).shape == (7, 5)
    # tournament với k lớn gần như luôn chọn ra cá thể tốt nhất
    chosen = selection(p5f, f5, rng, k=200, n_select=50)
    best_fit = f5.max()
    assert all(total_value(x, values) == best_fit for x in chosen)

    # crossover: pc=0 -> giữ nguyên; pc=1 -> mỗi gen của con đến từ một trong hai cha mẹ
    assert np.array_equal(crossover(parents, 0.0, rng), parents)
    kids = crossover(parents, 1.0, rng)
    for i in range(0, len(parents) - 1, 2):
        # lai ghép chỉ hoán đổi gen giữa hai con nên tổng số gen 1 của cặp không đổi,
        # và mỗi gen của con phải trùng gen của một trong hai cha mẹ ở cùng vị trí
        assert (kids[i].sum() + kids[i + 1].sum()
                == parents[i].sum() + parents[i + 1].sum()), "lai ghép làm đổi số gen 1"
        for c in (kids[i], kids[i + 1]):
            assert all(c[j] in (parents[i][j], parents[i + 1][j]) for j in range(5))
    assert parents.shape == kids.shape
    # số lẻ cha mẹ: cá thể cuối giữ nguyên
    odd = parents[:7]
    assert np.array_equal(crossover(odd, 1.0, rng)[6], odd[6])

    # mutation: pm=0 giữ nguyên, pm=1 đảo toàn bộ, không sửa mảng gốc
    assert np.array_equal(mutation(p5f, 0.0, rng), p5f)
    assert np.array_equal(mutation(p5f, 1.0, rng), 1 - p5f)
    snap = p5f.copy()
    mutation(p5f, 0.5, rng)
    assert np.array_equal(p5f, snap)
    rate = mutation(np.zeros((200, 50), dtype=np.int8), 0.1, rng).mean()
    assert 0.08 < rate < 0.12, f"tỉ lệ đột biến thực tế {rate}"

    # elitism: cá thể tốt nhất cũ không bị mất
    old_pop = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int8)
    old_fit = np.array([5, 9, 7])
    new_pop = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.int8)
    new_fit = np.array([1, 5, 7])
    ep, ef = elitism(old_pop, old_fit, new_pop, new_fit, n_elite=1)
    assert ef.max() == 9 and [0, 1] in ep.tolist() and ef.tolist() == [9, 5, 7]
    ep0, ef0 = elitism(old_pop, old_fit, new_pop, new_fit, n_elite=0)
    assert np.array_equal(ep0, new_pop) and np.array_equal(ef0, new_fit)

    # elitism: khi cả thế hệ mới đều tốt hơn ưu tú cũ thì không thay con nào
    ep, ef = elitism(old_pop, old_fit, np.array([[1, 1], [1, 1], [1, 1]], dtype=np.int8),
                     np.array([10, 11, 12]), n_elite=1)
    assert ef.tolist() == [10, 11, 12] and (ep == 1).all(), "thay con tốt bằng cha kém hơn"
    # hòa thì giữ con mới
    ep, ef = elitism(old_pop, np.array([5, 9, 7]), new_pop, np.array([9, 9, 9]), n_elite=1)
    assert np.array_equal(ep, new_pop) and ef.tolist() == [9, 9, 9]
    # n_elite=2: cặp thứ hai không đủ điều kiện thì chỉ thay cặp đầu
    ep, ef = elitism(old_pop, np.array([5, 9, 7]), new_pop, np.array([1, 8, 20]), n_elite=2)
    assert ef.max() == 20 and 9 in ef.tolist() and sorted(ef.tolist()) == [8, 9, 20]

    # should_stop
    assert not should_stop(5, 100) and should_stop(100, 100)
    assert should_stop(5, 100, stall=10, max_stall=10) and not should_stop(5, 100, stall=9, max_stall=10)
    print("[OK] Các hàm con (init, evaluate, selection, crossover, mutation, elitism, stop) đúng")

    # 7. Dừng sớm: history vẫn đủ max_iter, không giảm.
    _, bv, hist = run_ga(values, weights, capacity, max_iter=100, max_stall=5, seed=0)
    assert len(hist) == 100 and hist[-1] == bv
    print("[OK] Dừng sớm vẫn trả history đủ max_iter")

    # 8. Đối chiếu vét cạn trên vài instance nhỏ ngẫu nhiên: GA nên chạm tối ưu.
    chay_dung = 0
    for s in range(10):
        r = np.random.default_rng(100 + s)
        n_s = 12
        vs = r.integers(5, 50, n_s)
        ws = r.integers(5, 50, n_s)
        cap = int(ws.sum() * 0.4)
        opt = max(
            int(np.dot(vs, bits))
            for bits in product((0, 1), repeat=n_s)
            if int(np.dot(ws, bits)) <= cap
        )
        _, got, _ = run_ga(vs, ws, cap, pop_size=50, max_iter=100, seed=s)
        assert got <= opt, "GA vượt tối ưu: nghiệm không khả thi?"
        chay_dung += got == opt
    print(f"[OK] n=12: GA đạt đúng tối ưu vét cạn ở {chay_dung}/10 instance")

    # 9. Dữ liệu/tham số sai phải báo lỗi.
    for kwargs, mo_ta in [
        (dict(pop_size=1), "pop_size < 2"),
        (dict(pop_size=50.5), "pop_size là số thực"),
        (dict(max_iter=10.5), "max_iter là số thực"),
        (dict(pop_size=True), "pop_size là bool"),
        (dict(pop_size="50"), "pop_size là chuỗi"),
        (dict(pop_size=float("nan")), "pop_size là NaN"),
        (dict(tournament_k=2.5), "tournament_k là số thực"),
        (dict(n_elite=-1), "n_elite âm"),
        (dict(n_elite=51), "n_elite > pop_size"),
        (dict(max_stall=0), "max_stall < 1"),
        (dict(max_iter=0), "max_iter < 1"),
        (dict(pc=1.5), "pc ngoài [0,1]"),
        (dict(pm=-0.1), "pm ngoài [0,1]"),
    ]:
        try:
            run_ga(values, weights, capacity, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"run_ga không báo lỗi với {mo_ta}")
    print("[OK] Tham số sai bị từ chối")

    # float nguyên (50.0) từ GUI vẫn được chấp nhận và cho cùng kết quả với 50
    a = run_ga(values, weights, capacity, pop_size=50.0, max_iter=100.0, seed=5)
    b = run_ga(values, weights, capacity, pop_size=50, max_iter=100, seed=5)
    assert a[1] == b[1] and a[2] == b[2] and len(a[2]) == 100
    print("[OK] pop_size=50.0 được chấp nhận như 50")

    print("\nTất cả kiểm tra của ga.py đã đạt.")