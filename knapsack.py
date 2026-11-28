"""Bài toán Knapsack 0/1: kiểm tra dữ liệu, hàm thích nghi và hàm sửa nghiệm.

Module này được GA (ga.py) và WOA (woa.py) dùng chung, theo quy ước 1 và 2
trong Project_integrate.docx: hai thuật toán phải dùng cùng một hàm thích nghi
và cùng một cách xử lý ràng buộc, nếu không thì phần so sánh ở Chương 3 không
còn công bằng.

Mô hình bài toán:
    maximize    sum(v_i * x_i)
    subject to  sum(w_i * x_i) <= W,  x_i thuoc {0, 1}

Phụ trách: Vũ.
"""
import numpy as np

__all__ = [
    "validate_instance",
    "total_value",
    "total_weight",
    "is_feasible",
    "removal_order",
    "repair",
    "fitness",
    "evaluate",
]


def validate_instance(values, weights, capacity):
    """Kiểm tra và chuẩn hóa một bộ dữ liệu Knapsack.

    Nên gọi một lần ở đầu run_ga()/run_woa()/experiment.py để lỗi dữ liệu lộ ra
    ngay, thay vì chạy xong mới phát hiện kết quả vô nghĩa.

    Tham số:
        values: list[int] hoặc np.ndarray, giá trị các vật, độ dài n.
        weights: list[int] hoặc np.ndarray, trọng lượng các vật, độ dài n.
        capacity: int, sức chứa W.

    Trả về:
        (values, weights, capacity) đã chuẩn hóa về np.ndarray dtype int64 và int.

    Ngoại lệ:
        ValueError nếu dữ liệu không hợp lệ (lệch độ dài, số âm, không nguyên...).
    """
    values = np.asarray(values)
    weights = np.asarray(weights)

    if values.ndim != 1 or weights.ndim != 1:
        raise ValueError("values và weights phải là mảng một chiều.")
    if values.size != weights.size:
        raise ValueError(
            f"values (n={values.size}) và weights (n={weights.size}) phải cùng độ dài."
        )
    if values.size == 0:
        raise ValueError("Bài toán phải có ít nhất một vật.")
    if not np.issubdtype(values.dtype, np.number) or not np.issubdtype(
        weights.dtype, np.number
    ):
        raise ValueError("values và weights phải chứa số.")
    if not np.all(values == np.floor(values)) or not np.all(weights == np.floor(weights)):
        raise ValueError("values và weights phải là số nguyên.")
    if np.any(values < 0):
        raise ValueError("values không được chứa số âm.")
    if np.any(weights < 0):
        raise ValueError("weights không được chứa số âm.")

    if capacity != int(capacity):
        raise ValueError("capacity phải là số nguyên.")
    capacity = int(capacity)
    if capacity < 0:
        raise ValueError("capacity không được âm.")

    return values.astype(np.int64), weights.astype(np.int64), capacity


def _as_solution(x, n):
    """Chuẩn hóa một nghiệm về np.ndarray dtype int8 chứa 0/1, độ dài n.

    Luôn trả về một bản sao, nên các hàm gọi nó không bao giờ sửa vào mảng gốc
    của người dùng (quan trọng với repair: xem docstring của repair).
    """
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("Nghiệm x phải là mảng một chiều.")
    if x.size != n:
        raise ValueError(f"Nghiệm x có độ dài {x.size}, trong khi bài toán có n={n} vật.")
    if not np.all(np.isin(x, (0, 1))):
        raise ValueError("Nghiệm x chỉ được chứa giá trị 0 hoặc 1.")
    return x.astype(np.int8)


def total_value(x, values):
    """Tổng giá trị của các vật được chọn trong x: sum(v_i * x_i)."""
    values = np.asarray(values)
    x = _as_solution(x, values.size)
    return int(values @ x)


def total_weight(x, weights):
    """Tổng trọng lượng của các vật được chọn trong x: sum(w_i * x_i)."""
    weights = np.asarray(weights)
    x = _as_solution(x, weights.size)
    return int(weights @ x)


def is_feasible(x, weights, capacity):
    """Kiểm tra nghiệm x có thỏa ràng buộc sức chứa hay không: sum(w_i * x_i) <= W."""
    return total_weight(x, weights) <= capacity


def removal_order(values, weights):
    """Thứ tự ưu tiên gỡ vật khi nghiệm vượt sức chứa, dùng cho repair().

    Sắp xếp **tăng dần** theo khóa ba tầng (tỉ lệ v/w, trọng lượng w, chỉ số i):

    1. Tỉ lệ v_i / w_i tăng dần: vật "kém hiệu quả" nhất bị gỡ trước, vì mỗi đơn
       vị trọng lượng giải phóng được phải trả bằng ít giá trị nhất.
    2. Khi tỉ lệ bằng nhau: gỡ vật **nhẹ** trước. Lúc đó mất mát giá trị tỉ lệ
       thuận với trọng lượng gỡ ra, nên gỡ từng vật nhẹ giúp dừng sát ngưỡng W
       hơn, tránh giải phóng thừa.
    3. Khi vẫn bằng nhau: gỡ vật có chỉ số nhỏ hơn. Tầng này không nhằm cải thiện
       chất lượng nghiệm, chỉ để kết quả **tất định**: cùng seed thì cùng kết quả
       trên mọi máy, đáp ứng yêu cầu tái lập ở mục 3.1.

    Vật có w_i = 0 được gán tỉ lệ vô cực nên luôn nằm cuối và thực tế không bao
    giờ bị gỡ — gỡ chúng không giải phóng được sức chứa nào mà vẫn mất giá trị.

    Trả về:
        np.ndarray chứa các chỉ số vật, theo thứ tự nên gỡ.
    """
    values = np.asarray(values)
    weights = np.asarray(weights)
    # np.maximum(weights, 1) chỉ để tránh chia cho 0; các vị trí w = 0 đã bị
    # np.where ghi đè bằng np.inf nên giá trị thương ở đó không được dùng.
    ratio = np.where(weights > 0, values / np.maximum(weights, 1), np.inf)
    index = np.arange(values.size)
    # np.lexsort: khóa cuối là khóa chính, nên thứ tự ưu tiên là ratio -> weights -> index.
    return np.lexsort((index, weights, ratio))


def repair(x, values, weights, capacity, order=None):
    """Sửa nghiệm x thành một nghiệm khả thi bằng cách gỡ bớt vật.

    Cơ chế: nếu x đã thỏa sức chứa thì giữ nguyên. Nếu vượt, lần lượt gỡ vật
    theo thứ tự của removal_order() cho đến khi tổng trọng lượng <= W.

    Hàm **chỉ gỡ ra, không thêm vào**. Đây là đúng định nghĩa đã chốt trong
    Project_integrate.docx: với x = [1,1,1,0,0] (w = 60 > 50) thì vật 3 bị gỡ,
    ra [1,1,0,0,0] với giá trị 160. Nếu repair thêm cả bước lấp đầy chỗ trống
    thì vật 4 sẽ được thêm vào và kết quả thành 205, không khớp tài liệu nữa.

    Hàm **không sửa mảng x gốc** mà trả về một bản sao. Nhờ vậy GA và WOA có thể
    repair một cá thể để tính độ thích nghi mà không làm biến dạng quần thể
    ngoài ý muốn.

    Tham số:
        x: nghiệm nhị phân độ dài n (list hoặc np.ndarray).
        values, weights: giá trị và trọng lượng các vật.
        capacity: sức chứa W.
        order: tùy chọn, thứ tự gỡ vật đã tính trước bằng removal_order().
            Truyền vào để tránh sắp xếp lại ở mỗi lần gọi khi chạy hàng loạt
            (experiment.py); để None thì hàm tự tính.

    Trả về:
        np.ndarray dtype int8 chứa 0/1, luôn thỏa sum(w_i * x_i) <= capacity.
    """
    weights = np.asarray(weights)
    x = _as_solution(x, weights.size)

    weight = int(weights @ x)
    if weight <= capacity:
        return x

    if order is None:
        order = removal_order(values, weights)

    for i in order:
        if x[i] == 1:
            x[i] = 0
            weight -= int(weights[i])
            if weight <= capacity:
                break
    return x


def fitness(x, values, weights, capacity, order=None):
    """Hàm thích nghi dùng chung cho GA và WOA: tổng giá trị của nghiệm đã repair.

    Theo quy ước 2 trong Project_integrate.docx, đây là hàm thích nghi duy nhất
    cả hai thuật toán được dùng. Nghiệm vi phạm ràng buộc được repair trước khi
    tính, nên hàm không bao giờ trả về giá trị của một nghiệm không khả thi.

    Nếu cần lấy cả nghiệm đã repair chứ không chỉ con số, dùng evaluate().

    Trả về:
        int, tổng giá trị sum(v_i * x_i) của nghiệm sau khi repair.
    """
    values = np.asarray(values)
    x_feasible = repair(x, values, weights, capacity, order=order)
    return int(values @ x_feasible)


def evaluate(x, values, weights, capacity, order=None):
    """Như fitness() nhưng trả về cả nghiệm đã repair.

    Dùng khi thuật toán muốn ghi nghiệm khả thi trở lại quần thể, hoặc khi cần
    lưu best_x — tránh phải gọi repair() rồi fitness() thành hai lần sửa nghiệm.

    Trả về:
        (x_feasible, value) với x_feasible là np.ndarray dtype int8 (0/1) luôn
        thỏa ràng buộc, value là int tổng giá trị của nó.
    """
    values = np.asarray(values)
    x_feasible = repair(x, values, weights, capacity, order=order)
    return x_feasible, int(values @ x_feasible)


if __name__ == "__main__":
    # Tự kiểm tra trên ví dụ 5 vật dùng xuyên suốt báo cáo (Project_integrate.docx).
    # Chạy: python knapsack.py
    from itertools import product

    from generator import get_example_5

    values, weights, capacity = get_example_5()
    values, weights, capacity = validate_instance(values, weights, capacity)

    # 1. Nghiệm tối ưu 220 (vật 2 và 3). Vét cạn 2^5 = 32 nghiệm để tự xác nhận
    #    con số trong tài liệu, không tin suông.
    best_value = -1
    best_x = None
    for bits in product((0, 1), repeat=values.size):
        x = np.array(bits, dtype=np.int8)
        if is_feasible(x, weights, capacity):
            value = total_value(x, values)
            if value > best_value:
                best_value, best_x = value, x
    assert best_value == 220, f"Tối ưu vét cạn ra {best_value}, tài liệu ghi 220"
    assert best_x.tolist() == [0, 1, 1, 0, 0], f"Nghiệm tối ưu ra {best_x.tolist()}"
    print(f"[OK] Vét cạn: nghiệm tối ưu = {best_value}, x = {best_x.tolist()}")

    # 2. fitness trên nghiệm tối ưu phải đúng 220 và không bị repair chạm vào.
    assert fitness([0, 1, 1, 0, 0], values, weights, capacity) == 220
    print("[OK] fitness([0,1,1,0,0]) = 220")

    # 3. Ví dụ repair trong tài liệu: [1,1,1,0,0] nặng 60 > 50 -> gỡ vật 3 -> 160.
    x_viphham = [1, 1, 1, 0, 0]
    assert total_weight(x_viphham, weights) == 60
    assert not is_feasible(x_viphham, weights, capacity)
    x_sua = repair(x_viphham, values, weights, capacity)
    assert x_sua.tolist() == [1, 1, 0, 0, 0], f"repair ra {x_sua.tolist()}, tài liệu ghi [1,1,0,0,0]"
    assert fitness(x_viphham, values, weights, capacity) == 160
    print(f"[OK] repair([1,1,1,0,0]) = {x_sua.tolist()}, fitness = 160")

    # 4. repair không được sửa mảng gốc của người gọi.
    assert x_viphham == [1, 1, 1, 0, 0], "repair đã làm biến dạng mảng x gốc"
    x_goc = np.array([1, 1, 1, 0, 0], dtype=np.int8)
    repair(x_goc, values, weights, capacity)
    assert x_goc.tolist() == [1, 1, 1, 0, 0], "repair đã làm biến dạng mảng x gốc"
    print("[OK] repair không làm biến dạng mảng x gốc")

    # 5. Mọi nghiệm trong 2^5 sau khi repair đều phải khả thi (quy ước 1).
    for bits in product((0, 1), repeat=values.size):
        assert is_feasible(repair(bits, values, weights, capacity), weights, capacity)
    print("[OK] repair trả về nghiệm khả thi cho cả 32 nghiệm của ví dụ 5 vật")

    # 6. Tất định: gọi lại nhiều lần phải cho cùng kết quả.
    ket_qua = {
        tuple(repair([1, 1, 1, 1, 1], values, weights, capacity).tolist()) for _ in range(100)
    }
    assert len(ket_qua) == 1, "repair cho kết quả khác nhau giữa các lần gọi"
    print(f"[OK] repair tất định: [1,1,1,1,1] -> {list(next(iter(ket_qua)))}")

    # 7. order truyền trước phải cho kết quả y hệt khi để None.
    order = removal_order(values, weights)
    for bits in product((0, 1), repeat=values.size):
        assert (
            repair(bits, values, weights, capacity, order=order).tolist()
            == repair(bits, values, weights, capacity).tolist()
        )
    print("[OK] Truyền order tính trước cho kết quả giống hệt")

    # 8. Dữ liệu sai phải báo lỗi, không âm thầm chạy tiếp.
    for args, mo_ta in [
        (([60, 100], [10], 50), "lệch độ dài"),
        (([60, -1], [10, 20], 50), "giá trị âm"),
        (([60, 100], [10, 20], -5), "sức chứa âm"),
        (([], [], 50), "không có vật"),
    ]:
        try:
            validate_instance(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_instance không báo lỗi với trường hợp {mo_ta}")
    print("[OK] validate_instance bắt được dữ liệu sai")

    print("\nTất cả kiểm tra của knapsack.py đã đạt.")
