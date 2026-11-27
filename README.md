# DoAnAI-nhom5

# Ứng dụng GA và WOA cho bài toán Knapsack

Đồ án kết thúc học phần Trí tuệ nhân tạo.

## Thành viên
- Nhóm trưởng: Nguyễn Phương Bảo Minh
- Thành viên: Bùi Phạm Xuân Nghi
- Thành viên: Lâm Nguyễn Tấn Phát
- Thành viên: Phạm Hoàng Lâm 

## Cấu trúc thư mục

```
DoAnAI-nhom5/
├── README.md
├── requirements.txt
├── .gitignore
├── knapsack.py
├── ga.py
├── woa.py
├── baseline.py
├── generator.py
├── experiment.py
├── visualize.py
├── gui.py
├── data/
└── results/
```

| File / Thư mục | Mô tả | Phụ trách |
|---|---|---|
| `knapsack.py` | Định nghĩa bài toán Knapsack 0/1: hàm thích nghi `fitness()` và hàm sửa nghiệm `repair()` dùng chung cho GA và WOA | TV3 |
| `ga.py` | Cài đặt giải thuật di truyền (GA) từ đầu: khởi tạo quần thể, chọn lọc, lai ghép, đột biến, elitism. Hàm chính `run_ga()` | TV1 |
| `woa.py` | Cài đặt giải thuật tối ưu hóa cá voi (WOA) nhị phân từ đầu: bao vây, xoắn ốc, tìm kiếm, nhị phân hóa bằng sigmoid. Hàm chính `run_woa()` | TV2 |
| `baseline.py` | Quy hoạch động (cho nghiệm tối ưu) và Greedy theo tỉ lệ giá trị/trọng lượng, dùng làm mốc đối chứng | TV3 |
| `generator.py` | Sinh dữ liệu thử nghiệm (uncorrelated, weakly correlated, strongly correlated, subset-sum) và ví dụ 5 vật `get_example_5()` | TV3 |
| `experiment.py` | Chạy thực nghiệm hàng loạt (mỗi cấu hình 30 lần), ghi best, mean, worst, std, thời gian, gap và xuất file CSV | TV3 |
| `visualize.py` | Vẽ đường hội tụ, boxplot, biểu đồ so sánh thời gian chạy | TV2 |
| `gui.py` | Giao diện chương trình dạng form: nhập hoặc sinh dữ liệu, chọn thuật toán, chỉnh tham số, hiển thị kết quả và đồ thị hội tụ | TV4 |
| `data/` | Chứa dữ liệu đầu vào (các bộ dữ liệu Knapsack) | Cả nhóm |
| `results/` | Chứa kết quả thực nghiệm (file CSV, hình biểu đồ) | TV3 |
| `requirements.txt` | Danh sách thư viện Python cần cài | Cả nhóm |

### Quy ước dùng chung

- Hai hàm thuật toán có cùng đầu vào và đầu ra:
  - `run_ga(values, weights, capacity, pop_size, max_iter, pc, pm, seed)`
  - `run_woa(values, weights, capacity, pop_size, max_iter, b, seed)`
  - Cả hai trả về `(best_x, best_value, history)`.
- Mọi nghiệm trả về đều thỏa ràng buộc sức chứa, nhờ hàm `repair()` trong `knapsack.py`.
- Ví dụ 5 vật dùng xuyên suốt: values = [60, 100, 120, 45, 50], weights = [10, 20, 30, 15, 25], capacity = 50 (nghiệm tối ưu: 220).

## Cài đặt
pip install -r requirements.txt

## Chạy chương trình
python gui.py
