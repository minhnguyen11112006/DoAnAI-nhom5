"""Sinh dữ liệu Knapsack và ví dụ 5 vật get_example_5(). Phụ trách: Vũ.

Hiện tại chỉ có ví dụ 5 vật dùng xuyên suốt báo cáo (hạn 29/11). Các hàm sinh
dữ liệu uncorrelated / weakly correlated / strongly correlated / subset-sum và
sức chứa chặt/rộng sẽ bổ sung trong cùng module này (hạn 2/12).
"""
import numpy as np

__all__ = ["EXAMPLE_5_OPTIMAL_VALUE", "EXAMPLE_5_GREEDY_VALUE", "get_example_5"]

# Nghiệm tối ưu của ví dụ 5 vật: chọn vật 2 và 3, tổng trọng lượng đúng 50.
EXAMPLE_5_OPTIMAL_VALUE = 220
# Greedy theo tỉ lệ v/w chỉ đạt 205 (chọn vật 1, 2, 4) — dùng để minh họa ở mục 1.3.
EXAMPLE_5_GREEDY_VALUE = 205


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
