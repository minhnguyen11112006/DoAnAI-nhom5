"""Quy hoạch động và Greedy làm mốc đối chứng. Phụ trách: Vũ.

Hai thuật toán ở đây không phải metaheuristic, chúng là **mốc so sánh**:

- `solve_dp()` cho **nghiệm tối ưu chính xác**. Dùng để tính gap của GA và WOA
  ở Chương 3: gap = (tối_ưu - nghiệm_tìm_được) / tối_ưu * 100%.
- `solve_greedy()` cho nghiệm xấp xỉ **nhanh nhưng không đảm bảo tối ưu**. Dùng
  ở mục 1.3 để cho thấy vì sao cần đến GA/WOA, và làm mốc dưới ở Chương 3:
  một metaheuristic mà không thắng nổi Greedy thì coi như vô dụng.
- `solve_bruteforce()` vét cạn O(2^n), chỉ dùng cho n nhỏ để kiểm chứng rằng
  `solve_dp()` cài đúng, và để minh họa độ phức tạp O(2^n) ở mục 1.3.

Trên ví dụ 5 vật: DP ra 220, Greedy ra 205, vét cạn ra 220.
"""
import numpy as np

from knapsack import validate_instance

__all__ = [
    "DEFAULT_MAX_DP_CELLS",
    "DPTooLargeError",
    "dp_cell_count",
    "can_solve_dp",
    "solve_dp",
    "solve_greedy",
    "solve_bruteforce",
]

# Ngưỡng an toàn cho bảng quy hoạch động, tính theo số ô n*(W+1).
#
# Ngưỡng này được chọn từ số đo thật, không phỏng đoán. Cấu hình lớn nhất trong
# kế hoạch thực nghiệm (n=1000, trọng lượng 1..1000, sức chứa rộng 75%) cần
# khoảng 3,7*10^8 ô và chạy hết 2,7 giây với đỉnh bộ nhớ 57 MB — vẫn thừa sức.
# Vì chi phí tăng tuyến tính theo số ô, mốc 10^9 ô tương ứng khoảng 150 MB và
# dưới 10 giây, đủ rộng để mọi tình huống trong outline đều có nghiệm tối ưu
# thật làm mốc, mà vẫn chặn được trường hợp W lớn bất thường làm treo máy.
#
# Lưu ý: DP chỉ chạy **một lần cho mỗi bộ dữ liệu**, không phải mỗi lần chạy
# thuật toán, nên vài giây ở đây không ảnh hưởng tổng thời gian thực nghiệm.
DEFAULT_MAX_DP_CELLS = 10**9


class DPTooLargeError(Exception):
    """Bảng quy hoạch động quá lớn so với ngưỡng cho phép.

    experiment.py bắt riêng ngoại lệ này để chuyển sang tính gap theo
    best-known thay vì gap theo nghiệm tối ưu (xem mục 3.1 của báo cáo).
    """


def dp_cell_count(n, capacity):
    """Số ô của bảng quy hoạch động: n*(W+1).

    Đây là đại lượng quyết định cả thời gian chạy O(nW) và bộ nhớ của DP, nên
    tách thành hàm riêng để experiment.py ước lượng trước khi gọi solve_dp().
    """
    return int(n) * (int(capacity) + 1)


def can_solve_dp(n, capacity, max_cells=DEFAULT_MAX_DP_CELLS):
    """Kiểm tra DP có chạy được trong ngưỡng cho phép hay không, trả về bool.

    Dùng để quyết định mốc so sánh trước khi chạy, thay vì gọi solve_dp() rồi
    bắt ngoại lệ.
    """
    return dp_cell_count(n, capacity) <= max_cells


def solve_dp(values, weights, capacity, return_solution=True,
             max_cells=DEFAULT_MAX_DP_CELLS):
    """Giải Knapsack 0/1 **chính xác** bằng quy hoạch động, độ phức tạp O(nW).

    Ý tưởng: gọi f(i, c) là giá trị lớn nhất đạt được khi chỉ xét i vật đầu tiên
    với sức chứa c. Mỗi vật chỉ có hai khả năng — không lấy, hoặc lấy:

        f(i, c) = max( f(i-1, c),  f(i-1, c - w_i) + v_i )   nếu c >= w_i
        f(i, c) = f(i-1, c)                                   nếu c <  w_i

    Đáp số là f(n, W). Vì f(i, .) chỉ phụ thuộc f(i-1, .), ta không cần giữ cả
    bảng hai chiều mà chỉ cần **một mảng một chiều `dp` dài W+1** rồi cập nhật
    dần qua từng vật — bộ nhớ giảm từ O(nW) xuống O(W).

    Ở đây mỗi vật được cập nhật bằng một phép toán vector của numpy thay vì
    vòng lặp Python trên từng sức chứa, nên nhanh hơn hàng chục lần. `cand` được
    tính trước khi ghi vào `dp`, nên mọi so sánh đều dựa trên giá trị của hàng
    i-1 — đúng yêu cầu của bài toán 0/1 (mỗi vật dùng tối đa một lần).

    Để truy lại **nghiệm** chứ không chỉ giá trị, ta ghi vết: với mỗi vật lưu
    một mảng bit "tại sức chứa c thì có lấy vật này không". Mảng bit được đóng
    gói bằng np.packbits nên tốn n*(W+1)/8 byte, nhẹ hơn 8 lần so với mảng bool.

    Tham số:
        values, weights: giá trị và trọng lượng các vật.
        capacity: sức chứa W.
        return_solution: True thì trả về cả nghiệm x (cần bảng vết, bộ nhớ
            n*(W+1)/8 byte). False thì chỉ tính giá trị tối ưu với bộ nhớ O(W) —
            dùng khi chỉ cần con số để tính gap trên bài toán lớn.
        max_cells: ngưỡng n*(W+1) cho phép. Vượt ngưỡng thì raise DPTooLargeError
            thay vì làm treo máy.

    Trả về:
        (x, best_value). Nếu return_solution=False thì x là None.

    Ngoại lệ:
        DPTooLargeError nếu bảng vượt max_cells.
        ValueError nếu dữ liệu không hợp lệ.
    """
    values, weights, capacity = validate_instance(values, weights, capacity)
    n = values.size

    cells = dp_cell_count(n, capacity)
    if cells > max_cells:
        raise DPTooLargeError(
            f"Bảng DP cần n*(W+1) = {n}*{capacity + 1} = {cells:,} ô, "
            f"vượt ngưỡng {max_cells:,}. Hãy dùng best-known làm mốc so sánh "
            f"thay cho nghiệm tối ưu."
        )

    dp = np.zeros(capacity + 1, dtype=np.int64)
    # keep[i] là mảng bit đã đóng gói cho vật i; None nghĩa là vật i không bao
    # giờ được lấy (vì w_i > W), khỏi tốn bộ nhớ cho một hàng toàn 0.
    keep = [None] * n if return_solution else None

    for i in range(n):
        w = int(weights[i])
        v = int(values[i])
        if w > capacity:
            continue

        # cand[c-w] = giá trị nếu lấy vật i tại sức chứa c, với c chạy từ w đến W.
        # Phép "+ v" tạo mảng mới nên cand giữ nguyên giá trị của hàng i-1.
        cand = dp[: capacity + 1 - w] + v
        tail = dp[w:]
        better = cand > tail

        if return_solution:
            row = np.zeros(capacity + 1, dtype=bool)
            row[w:] = better
            keep[i] = np.packbits(row)

        dp[w:] = np.where(better, cand, tail)

    best_value = int(dp[capacity])

    if not return_solution:
        return None, best_value

    # Truy vết từ vật cuối về vật đầu: nếu tại sức chứa còn lại c mà vật i từng
    # được chọn, thì lấy nó và giảm c đi w_i.
    # np.packbits mặc định dùng bitorder='big': phần tử thứ j nằm ở byte j//8,
    # tại bit thứ 7-(j%8). Đọc trực tiếp một bit như vậy là O(1), nhanh hơn nhiều
    # so với np.unpackbits cả hàng dài W+1 ô cho từng vật.
    x = np.zeros(n, dtype=np.int8)
    c = capacity
    for i in range(n - 1, -1, -1):
        if keep[i] is None:
            continue
        if (keep[i][c >> 3] >> (7 - (c & 7))) & 1:
            x[i] = 1
            c -= int(weights[i])

    return x, best_value


def solve_greedy(values, weights, capacity):
    """Giải Knapsack 0/1 bằng Greedy theo tỉ lệ v/w, độ phức tạp O(n log n).

    Ý tưởng: xét các vật theo tỉ lệ giá trị trên trọng lượng **giảm dần** —
    tức "đáng giá trên mỗi đơn vị sức chứa" cao nhất trước — vật nào còn vừa
    chỗ thì lấy, không vừa thì bỏ qua và xét tiếp vật sau.

    Thuật toán này **không đảm bảo tối ưu** với bài toán 0/1. Trên ví dụ 5 vật nó
    lấy vật 1, 2, 4 được 205, trong khi tối ưu là lấy vật 2, 3 được 220 — kém
    đúng 15 đơn vị. Lý do: Greedy bị "mồi" bởi vật 1 có tỉ lệ cao nhất (6,0),
    nhưng nghiệm tối ưu lại không chứa vật 1. Đây chính là minh họa cho mục 1.3.

    Thứ tự xét được định bằng khóa ba tầng (tỉ lệ giảm dần, trọng lượng tăng
    dần, chỉ số tăng dần). Hai tầng sau xử lý trường hợp hòa tỉ lệ: ưu tiên vật
    nhẹ để còn chỗ cho vật khác, và nếu vẫn hòa thì theo chỉ số để kết quả
    **tất định**. Vật có w=0 được gán tỉ lệ vô cực nên luôn được xét trước — lấy
    chúng là giá trị miễn phí.

    Trả về:
        (x, value) với x là np.ndarray dtype int8 (0/1) thỏa ràng buộc.
    """
    values, weights, capacity = validate_instance(values, weights, capacity)

    ratio = np.where(weights > 0, values / np.maximum(weights, 1), np.inf)
    index = np.arange(values.size)
    # np.lexsort: khóa cuối là khóa chính. Dùng -ratio để tỉ lệ giảm dần.
    order = np.lexsort((index, weights, -ratio))

    x = np.zeros(values.size, dtype=np.int8)
    remaining = capacity
    for i in order:
        w = int(weights[i])
        if w <= remaining:
            x[i] = 1
            remaining -= w

    return x, int(values @ x)


def solve_bruteforce(values, weights, capacity, max_n=25):
    """Giải Knapsack 0/1 bằng vét cạn O(2^n). Chỉ dùng cho n nhỏ.

    Hàm này **không dùng trong thực nghiệm chính** — nó có hai mục đích: kiểm
    chứng rằng solve_dp() cài đúng (hai cách khác nhau phải ra cùng một kết
    quả), và cho số liệu minh họa độ phức tạp O(2^n) ở mục 1.3.

    Duyệt toàn bộ 2^n tập con bằng cách coi mỗi số nguyên từ 0 đến 2^n - 1 như
    một vector nhị phân độ dài n, giữ lại tập con khả thi có giá trị lớn nhất.

    Tham số:
        max_n: chặn an toàn. n=25 đã là hơn 33 triệu tập con; n=30 là hơn một tỉ.

    Trả về:
        (x, best_value).

    Ngoại lệ:
        ValueError nếu n > max_n.
    """
    values, weights, capacity = validate_instance(values, weights, capacity)
    n = values.size
    if n > max_n:
        raise ValueError(
            f"Vét cạn cần duyệt 2^{n} tập con, quá lớn (giới hạn max_n={max_n}). "
            f"Dùng solve_dp() cho bài toán này."
        )

    bits = np.arange(n, dtype=np.int64)
    best_value = -1
    best_x = None
    for mask in range(1 << n):
        x = ((mask >> bits) & 1).astype(np.int8)
        if int(weights @ x) <= capacity:
            value = int(values @ x)
            if value > best_value:
                best_value, best_x = value, x

    return best_x, best_value


if __name__ == "__main__":
    # Tự kiểm tra. Chạy: python baseline.py
    from generator import (
        EXAMPLE_5_GREEDY_VALUE,
        EXAMPLE_5_OPTIMAL_VALUE,
        get_example_5,
    )
    from knapsack import is_feasible, total_value, total_weight

    values, weights, capacity = get_example_5()

    # 1. DP phải ra đúng nghiệm tối ưu 220 với x = [0,1,1,0,0] (vật 2 và 3).
    x_dp, v_dp = solve_dp(values, weights, capacity)
    assert v_dp == EXAMPLE_5_OPTIMAL_VALUE, f"DP ra {v_dp}, tài liệu ghi 220"
    assert x_dp.tolist() == [0, 1, 1, 0, 0], f"DP ra nghiệm {x_dp.tolist()}"
    assert total_value(x_dp, values) == v_dp, "Giá trị trả về không khớp với nghiệm"
    assert is_feasible(x_dp, weights, capacity)
    print(f"[OK] DP: {v_dp}, x = {x_dp.tolist()}, w = {total_weight(x_dp, weights)}/{capacity}")

    # 2. Greedy phải ra 205 với x = [1,1,0,1,0] (vật 1, 2, 4) — kém tối ưu 15.
    x_gr, v_gr = solve_greedy(values, weights, capacity)
    assert v_gr == EXAMPLE_5_GREEDY_VALUE, f"Greedy ra {v_gr}, tài liệu ghi 205"
    assert x_gr.tolist() == [1, 1, 0, 1, 0], f"Greedy ra nghiệm {x_gr.tolist()}"
    assert is_feasible(x_gr, weights, capacity)
    print(f"[OK] Greedy: {v_gr}, x = {x_gr.tolist()}, kém tối ưu {v_dp - v_gr} đơn vị")

    # 3. Vét cạn phải khớp DP.
    x_bf, v_bf = solve_bruteforce(values, weights, capacity)
    assert v_bf == v_dp, f"Vét cạn ra {v_bf} nhưng DP ra {v_dp}"
    print(f"[OK] Vét cạn khớp DP: {v_bf}")

    # 4. return_solution=False phải cho cùng giá trị (đường tiết kiệm bộ nhớ).
    x_none, v_only = solve_dp(values, weights, capacity, return_solution=False)
    assert x_none is None and v_only == v_dp
    print("[OK] solve_dp(return_solution=False) cho cùng giá trị, không trả nghiệm")

    # 5. Đối chiếu DP với vét cạn trên 200 bài toán ngẫu nhiên nhỏ. Đây là phép
    #    kiểm tra quan trọng nhất của file: hai thuật toán độc lập phải luôn
    #    đồng ý, và nghiệm DP truy vết ra phải khớp đúng giá trị DP báo.
    rng = np.random.default_rng(2026)
    for _ in range(200):
        n = int(rng.integers(1, 13))
        v = rng.integers(0, 100, n)
        w = rng.integers(0, 40, n)
        cap = int(rng.integers(0, int(w.sum()) + 1)) if w.sum() > 0 else 0

        x1, v1 = solve_dp(v, w, cap)
        _, v2 = solve_bruteforce(v, w, cap)
        assert v1 == v2, f"DP {v1} != vét cạn {v2} với v={v.tolist()}, w={w.tolist()}, W={cap}"
        assert total_value(x1, v) == v1, "Nghiệm truy vết không khớp giá trị DP"
        assert is_feasible(x1, w, cap), "Nghiệm DP vượt sức chứa"

        x3, v3 = solve_greedy(v, w, cap)
        assert is_feasible(x3, w, cap), "Nghiệm Greedy vượt sức chứa"
        assert v3 <= v1, f"Greedy {v3} không được vượt tối ưu {v1}"
    print("[OK] DP khớp vét cạn trên 200 bài toán ngẫu nhiên; Greedy luôn <= tối ưu")

    # 6. Các trường hợp biên: không vật nào vừa, sức chứa 0, vật trọng lượng 0.
    x, v = solve_dp([10, 20], [100, 200], 50)
    assert v == 0 and x.tolist() == [0, 0], "Không vật nào vừa thì phải ra nghiệm rỗng"
    x, v = solve_dp([10, 20], [1, 2], 0)
    assert v == 0, "Sức chứa 0 thì giá trị phải là 0"
    x, v = solve_dp([10, 20], [0, 5], 3)
    assert v == 10 and x.tolist() == [1, 0], "Vật trọng lượng 0 phải luôn được lấy"
    x, v = solve_greedy([10, 20], [0, 5], 3)
    assert v == 10 and x.tolist() == [1, 0], "Greedy phải lấy vật trọng lượng 0 trước"
    print("[OK] Các trường hợp biên đều đúng")

    # 7. Ngưỡng bộ nhớ phải chặn trước khi làm treo máy, và chặn đúng lúc.
    assert can_solve_dp(100, 1000) is True
    assert can_solve_dp(1000, 10**9) is False
    try:
        solve_dp([1, 2], [1, 2], 10**9)
    except DPTooLargeError:
        pass
    else:
        raise AssertionError("solve_dp không chặn khi bảng DP quá lớn")
    print("[OK] DPTooLargeError chặn đúng khi bảng DP vượt ngưỡng")

    # 8. Vét cạn phải từ chối n quá lớn thay vì chạy đến hết đời.
    try:
        solve_bruteforce(np.ones(40, dtype=np.int64), np.ones(40, dtype=np.int64), 10)
    except ValueError:
        pass
    else:
        raise AssertionError("solve_bruteforce không chặn n quá lớn")
    print("[OK] solve_bruteforce chặn n quá lớn")

    print("\nTất cả kiểm tra của baseline.py đã đạt.")
