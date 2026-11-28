"""Sinh dữ liệu Knapsack và ví dụ 5 vật get_example_5(). Phụ trách: Vũ.

Bốn kiểu dữ liệu ở đây theo cách sinh chuẩn của Pisinger (Martello–Pisinger–Toth,
và Pisinger, "Where are the hard knapsack problems?", 2005), là cách sinh được
dùng rộng rãi trong các bài báo về Knapsack. Trọng lượng luôn lấy từ phân phối
đều U[1, R] với R là "khoảng dữ liệu" (data range), còn giá trị thay đổi theo
mức tương quan với trọng lượng:

    uncorrelated         v_i ~ U[1, R]                      — độc lập với w_i
    weakly_correlated    v_i ~ U[w_i - R/10, w_i + R/10]     — tương quan yếu
    strongly_correlated  v_i = w_i + R/10                    — tương quan chặt
    subset_sum           v_i = w_i                           — bài toán tổng con

Mức tương quan quyết định **độ khó** của bài toán, nên đây chính là trục "kiểu
dữ liệu" trong các tình huống thử nghiệm ở mục 3.1:

- Uncorrelated: tỉ lệ v/w phân tán rộng, nên vật "đáng giá" và vật "không đáng
  giá" rất dễ phân biệt. Greedy và metaheuristic đều làm tốt. Đây là loại dễ.
- Strongly correlated: v_i/w_i = 1 + (R/10)/w_i, mọi vật có tỉ lệ gần như nhau
  nên thông tin tỉ lệ gần như vô dụng; bài toán trở thành "ghép sao cho tổng
  trọng lượng khít W nhất". Đây là loại khó kinh điển.
- Subset-sum: mọi vật có tỉ lệ **đúng bằng 1**, tỉ lệ mất hoàn toàn khả năng
  phân biệt. Nghiệm tối ưu luôn <= W, và gap chính là phần sức chứa bỏ trống.
- Weakly correlated: nằm giữa hai mức trên.

Mỗi bộ dữ liệu được xác định hoàn toàn bởi (n, kiểu, tỉ lệ sức chứa, R, seed),
nên cùng tham số luôn sinh lại đúng bộ dữ liệu đó — yêu cầu tái lập ở mục 3.1.
"""
import numpy as np

from knapsack import validate_instance

__all__ = [
    "EXAMPLE_5_OPTIMAL_VALUE",
    "EXAMPLE_5_GREEDY_VALUE",
    "INSTANCE_TYPES",
    "DEFAULT_DATA_RANGE",
    "CAPACITY_TIGHT",
    "CAPACITY_LOOSE",
    "SIZE_GROUPS",
    "get_example_5",
    "make_capacity",
    "generate_instance",
    "instance_name",
]

# Nghiệm tối ưu của ví dụ 5 vật: chọn vật 2 và 3, tổng trọng lượng đúng 50.
EXAMPLE_5_OPTIMAL_VALUE = 220
# Greedy theo tỉ lệ v/w chỉ đạt 205 (chọn vật 1, 2, 4) — dùng để minh họa ở mục 1.3.
EXAMPLE_5_GREEDY_VALUE = 205

# Bốn kiểu dữ liệu dùng ở mục 3.1, xếp theo mức tương quan tăng dần (độ khó tăng).
INSTANCE_TYPES = (
    "uncorrelated",
    "weakly_correlated",
    "strongly_correlated",
    "subset_sum",
)

# Khoảng dữ liệu R. Giá trị 1000 là mức Pisinger dùng phổ biến nhất.
DEFAULT_DATA_RANGE = 1000

# Hai mức sức chứa ở mục 3.1: chặt và rộng, tính theo phần trăm tổng trọng lượng.
CAPACITY_TIGHT = 0.25
CAPACITY_LOOSE = 0.75

# Các cỡ bài toán theo ba nhóm trong outline mục 3.1. Nhóm "small" có DP làm mốc
# tối ưu chắc chắn; nhóm "large" dùng để xét khả năng mở rộng.
SIZE_GROUPS = {
    "small": (10, 20),
    "medium": (50, 100),
    "large": (200, 1000),
}


def get_example_5():
    """Ví dụ 5 vật dùng xuyên suốt báo cáo (Project_integrate.docx, mục 2).

    Bộ số này được chọn vì Greedy theo tỉ lệ v/w cho kết quả 205, kém nghiệm tối
    ưu 220 đúng 15 đơn vị. Nhờ vậy cùng một ví dụ vừa minh họa được bài toán,
    vừa cho thấy vì sao cần đến GA và WOA.

        Vật   w_i   v_i   v_i/w_i
        1      10    60     6,0
        2      20   100     5,0
        3      30   120     4,0
        4      15    45     3,0
        5      25    50     2,0
        Sức chứa W = 50

    Dùng ở mục 1.2 (mô hình toán, nghiệm tối ưu 220), mục 1.3 (hạn chế của
    Greedy), mục 2.2 (minh họa một vòng lặp GA/WOA) và mục 3.1 (kiểm thử cơ bản:
    cả hai thuật toán phải tìm ra 220 với n nhỏ như vậy).

    Trả về:
        (values, weights, capacity) với values, weights là np.ndarray dtype
        int64 độ dài 5, capacity là int.
    """
    values = np.array([60, 100, 120, 45, 50], dtype=np.int64)
    weights = np.array([10, 20, 30, 15, 25], dtype=np.int64)
    capacity = 50
    return values, weights, capacity


def make_capacity(weights, capacity_ratio):
    """Tính sức chứa W theo tỉ lệ phần trăm của tổng trọng lượng.

    Đây là cách đặt sức chứa chuẩn trong các bài báo về Knapsack: W tỉ lệ với
    tổng trọng lượng thay vì là một con số tuyệt đối, để độ "chặt" của ràng buộc
    không đổi khi n thay đổi. Nếu đặt W cố định thì n càng lớn ràng buộc càng
    chặt, và không còn so sánh được giữa các cỡ bài toán.

    Tham số:
        weights: trọng lượng các vật.
        capacity_ratio: tỉ lệ trong khoảng (0, 1]. Dùng CAPACITY_TIGHT = 0,25
            cho sức chứa chặt và CAPACITY_LOOSE = 0,75 cho sức chứa rộng.

    Trả về:
        int, sức chứa W, luôn nằm trong [1, tổng trọng lượng].

    Ngoại lệ:
        ValueError nếu capacity_ratio không thuộc (0, 1].
    """
    if not 0 < capacity_ratio <= 1:
        raise ValueError(f"capacity_ratio phải thuộc (0, 1], nhận được {capacity_ratio}.")

    total = int(np.sum(np.asarray(weights)))
    capacity = int(round(total * capacity_ratio))
    # Chặn hai đầu: W = 0 thì nghiệm luôn rỗng, W >= tổng thì lấy hết mọi vật —
    # cả hai đều biến bài toán thành vô nghĩa, không còn gì để tối ưu.
    return max(1, min(capacity, total))


def generate_instance(n, instance_type="uncorrelated", capacity_ratio=CAPACITY_TIGHT,
                      data_range=DEFAULT_DATA_RANGE, seed=None):
    """Sinh một bộ dữ liệu Knapsack 0/1 theo cách sinh của Pisinger.

    Trọng lượng luôn là w_i ~ U[1, R]. Giá trị phụ thuộc kiểu dữ liệu:

    - "uncorrelated": v_i ~ U[1, R], độc lập hoàn toàn với w_i.
    - "weakly_correlated": v_i ~ U[w_i - R/10, w_i + R/10], cắt xuống tối thiểu 1
      để giá trị không âm (đúng quy ước v_i >= 1 của Pisinger).
    - "strongly_correlated": v_i = w_i + R/10, không có thành phần ngẫu nhiên nào
      trong giá trị.
    - "subset_sum": v_i = w_i.

    Tham số:
        n: số vật, phải >= 1.
        instance_type: một trong INSTANCE_TYPES.
        capacity_ratio: tỉ lệ sức chứa so với tổng trọng lượng, xem make_capacity().
        data_range: khoảng dữ liệu R, phải >= 10 để R/10 >= 1 (nếu R < 10 thì
            strongly_correlated sẽ suy biến thành subset_sum).
        seed: hạt giống. Cùng seed và cùng tham số thì luôn sinh ra đúng một bộ
            dữ liệu. Nên dùng seed **riêng** cho việc sinh dữ liệu, khác với seed
            truyền vào run_ga/run_woa, để không trộn lẫn hai nguồn ngẫu nhiên.

    Trả về:
        (values, weights, capacity) — cùng định dạng với get_example_5() và đúng
        định dạng đầu vào của run_ga()/run_woa().

    Ngoại lệ:
        ValueError nếu tham số không hợp lệ.
    """
    if int(n) != n or n < 1:
        raise ValueError(f"n phải là số nguyên >= 1, nhận được {n}.")
    if instance_type not in INSTANCE_TYPES:
        raise ValueError(
            f"instance_type không hợp lệ: {instance_type!r}. "
            f"Các kiểu cho phép: {', '.join(INSTANCE_TYPES)}."
        )
    if int(data_range) != data_range or data_range < 10:
        raise ValueError(f"data_range phải là số nguyên >= 10, nhận được {data_range}.")

    n = int(n)
    R = int(data_range)
    offset = R // 10  # chính là R/10 trong công thức của Pisinger
    rng = np.random.default_rng(seed)

    weights = rng.integers(1, R + 1, size=n)

    if instance_type == "uncorrelated":
        values = rng.integers(1, R + 1, size=n)
    elif instance_type == "weakly_correlated":
        # Giới hạn dưới có thể âm khi w_i nhỏ, nên phải cắt xuống tối thiểu 1.
        # rng.integers nhận cả mảng làm giới hạn, nên sinh được từng phần tử một
        # cách vector hóa thay vì phải lặp Python.
        values = rng.integers(weights - offset, weights + offset + 1)
        values = np.maximum(values, 1)
    elif instance_type == "strongly_correlated":
        values = weights + offset
    else:  # subset_sum
        values = weights.copy()

    capacity = make_capacity(weights, capacity_ratio)
    # Chạy qua validate_instance để bộ dữ liệu sinh ra chắc chắn hợp lệ ngay tại
    # nguồn, thay vì để lỗi lộ ra giữa lúc chạy thực nghiệm hàng loạt.
    return validate_instance(values, weights, capacity)


def instance_name(n, instance_type, capacity_ratio=CAPACITY_TIGHT,
                  data_range=DEFAULT_DATA_RANGE, seed=None):
    """Tên định danh ngắn gọn cho một bộ dữ liệu, dùng làm khóa trong CSV và tên hình.

    Ví dụ: instance_name(100, "strongly_correlated", 0.25, 1000, 7)
           -> "strongly_correlated_n100_R1000_c25_s7"

    Tên chứa đủ mọi tham số cần để sinh lại chính bộ dữ liệu đó, nên khi báo cáo
    dẫn một dòng kết quả thì người đọc tái lập được ngay. Giữ hàm này cùng chỗ
    với generate_instance() để tên và tham số không bao giờ lệch nhau.
    """
    phan_tram = int(round(capacity_ratio * 100))
    return f"{instance_type}_n{int(n)}_R{int(data_range)}_c{phan_tram}_s{seed}"


if __name__ == "__main__":
    # Tự kiểm tra. Chạy: python generator.py
    from baseline import solve_dp, solve_greedy
    from knapsack import is_feasible

    # 1. Ví dụ 5 vật không được thay đổi (kiểm tra hồi quy, vì cả báo cáo dựa vào nó).
    values, weights, capacity = get_example_5()
    assert values.tolist() == [60, 100, 120, 45, 50]
    assert weights.tolist() == [10, 20, 30, 15, 25]
    assert capacity == 50
    print("[OK] get_example_5() giữ nguyên bộ số trong tài liệu")

    R = DEFAULT_DATA_RANGE
    offset = R // 10

    # 2. Mỗi kiểu dữ liệu phải thỏa đúng công thức định nghĩa nó.
    v, w, c = generate_instance(500, "uncorrelated", seed=1)
    assert w.min() >= 1 and w.max() <= R and v.min() >= 1 and v.max() <= R
    # Độc lập thì hệ số tương quan phải gần 0 (với n=500 thì |r| < 0,15 là rất rộng rãi).
    r_unc = float(np.corrcoef(v, w)[0, 1])
    assert abs(r_unc) < 0.15, f"uncorrelated nhưng tương quan {r_unc:.3f}"

    v, w, c = generate_instance(500, "weakly_correlated", seed=1)
    assert np.all(v >= 1), "weakly_correlated phải có v_i >= 1"
    # Chỉ xét các vật không bị cắt ở biên dưới, phần còn lại phải nằm trong +-R/10.
    khong_bi_cat = w - offset >= 1
    assert np.all(np.abs(v[khong_bi_cat] - w[khong_bi_cat]) <= offset), (
        "weakly_correlated vượt khoảng +-R/10"
    )
    r_weak = float(np.corrcoef(v, w)[0, 1])

    v, w, c = generate_instance(500, "strongly_correlated", seed=1)
    assert np.all(v == w + offset), "strongly_correlated phải thỏa v_i = w_i + R/10"
    r_strong = float(np.corrcoef(v, w)[0, 1])

    v, w, c = generate_instance(500, "subset_sum", seed=1)
    assert np.all(v == w), "subset_sum phải thỏa v_i = w_i"

    assert abs(r_unc) < abs(r_weak) < abs(r_strong), (
        f"Tương quan phải tăng dần: {r_unc:.3f} < {r_weak:.3f} < {r_strong:.3f}"
    )
    print(
        f"[OK] Bốn kiểu dữ liệu đúng công thức; tương quan v-w tăng dần: "
        f"uncorrelated {r_unc:+.3f} -> weakly {r_weak:+.3f} -> strongly {r_strong:+.3f}"
    )

    # 3. Tái lập: cùng seed cho đúng một bộ dữ liệu, khác seed cho bộ khác.
    for kieu in INSTANCE_TYPES:
        a = generate_instance(50, kieu, seed=42)
        b = generate_instance(50, kieu, seed=42)
        d = generate_instance(50, kieu, seed=43)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2], (
            f"Cùng seed nhưng {kieu} sinh ra khác nhau"
        )
        assert not np.array_equal(a[1], d[1]), f"Khác seed nhưng {kieu} sinh ra giống nhau"
    print("[OK] Cùng seed luôn sinh lại đúng bộ dữ liệu, khác seed cho bộ khác")

    # 4. Sức chứa phải đúng tỉ lệ yêu cầu, và chặt phải nhỏ hơn rộng.
    for kieu in INSTANCE_TYPES:
        _, w_t, c_t = generate_instance(200, kieu, capacity_ratio=CAPACITY_TIGHT, seed=5)
        _, w_l, c_l = generate_instance(200, kieu, capacity_ratio=CAPACITY_LOOSE, seed=5)
        assert np.array_equal(w_t, w_l), "Cùng seed thì trọng lượng phải giống nhau"
        tong = int(w_t.sum())
        assert abs(c_t / tong - CAPACITY_TIGHT) < 0.001, f"Sức chứa chặt lệch: {c_t / tong:.4f}"
        assert abs(c_l / tong - CAPACITY_LOOSE) < 0.001, f"Sức chứa rộng lệch: {c_l / tong:.4f}"
        assert c_t < c_l
    print("[OK] Sức chứa chặt 25% và rộng 75% đều đúng tỉ lệ tổng trọng lượng")

    # 5. Tên định danh phải chứa đủ tham số để sinh lại bộ dữ liệu.
    ten = instance_name(100, "strongly_correlated", CAPACITY_TIGHT, 1000, 7)
    assert ten == "strongly_correlated_n100_R1000_c25_s7", ten
    print(f"[OK] instance_name(): {ten}")

    # 6. Tham số sai phải báo lỗi.
    for args, kwargs, mo_ta in [
        ((0,), {}, "n = 0"),
        ((10,), {"instance_type": "random"}, "kiểu dữ liệu không tồn tại"),
        ((10,), {"capacity_ratio": 0}, "tỉ lệ sức chứa = 0"),
        ((10,), {"capacity_ratio": 1.5}, "tỉ lệ sức chứa > 1"),
        ((10,), {"data_range": 5}, "data_range < 10"),
    ]:
        try:
            generate_instance(*args, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"generate_instance không báo lỗi với {mo_ta}")
    print("[OK] generate_instance bắt được tham số sai")

    # 7. Bộ dữ liệu sinh ra phải chạy được với mốc đối chứng, và DP phải khả thi.
    #    Đồng thời xem Greedy kém tối ưu bao nhiêu theo từng kiểu dữ liệu — đây là
    #    bằng chứng cho thấy trục "kiểu dữ liệu" ở mục 3.1 thật sự tạo ra khác biệt
    #    về độ khó, chứ không phải bốn tên gọi cho cùng một thứ.
    print("\nGap cua Greedy so voi nghiem toi uu (n=200, trung binh 10 bo du lieu):")
    print(f"  {'kieu du lieu':<22} {'suc chua chat':>15} {'suc chua rong':>15}")
    for kieu in INSTANCE_TYPES:
        dong = []
        for ratio in (CAPACITY_TIGHT, CAPACITY_LOOSE):
            gaps = []
            for s in range(10):
                v, w, c = generate_instance(200, kieu, capacity_ratio=ratio, seed=s)
                _, toi_uu = solve_dp(v, w, c, return_solution=False)
                x_gr, v_gr = solve_greedy(v, w, c)
                assert is_feasible(x_gr, w, c)
                assert v_gr <= toi_uu, f"Greedy {v_gr} vượt tối ưu {toi_uu}"
                gaps.append((toi_uu - v_gr) / toi_uu * 100)
            dong.append(float(np.mean(gaps)))
        print(f"  {kieu:<22} {dong[0]:>14.3f}% {dong[1]:>14.3f}%")

    print("\nTất cả kiểm tra của generator.py đã đạt.")
