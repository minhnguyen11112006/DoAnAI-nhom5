import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# CẤU HÌNH
# ---------------------------------------------------------------------------
USE_FAKE = True  # True: dùng kết quả giả; False: gọi run_ga / run_woa thật

SOURCES = ["Ví dụ 5 vật", "Sinh ngẫu nhiên", "Nhập tay"]
DATA_KINDS = ["Uncorrelated", "Weakly correlated", "Strongly correlated", "Subset-sum"]
RATIOS = ["25%", "50%", "75%"]
ALGO_CHOICES = ["GA", "WOA", "So sánh GA và WOA"]


# ---------------------------------------------------------------------------
# DỮ LIỆU (TẠM THỜI: khi generator.py của TV3 xong thì thay bằng hàm của TV3)
# ---------------------------------------------------------------------------
def example_5():
    """Ví dụ 5 vật dùng xuyên suốt báo cáo. Nghiệm tối ưu = 220."""
    values = [60, 100, 120, 45, 50]
    weights = [10, 20, 30, 15, 25]
    return values, weights, 50


def generate_data(n, kind, cap_ratio, seed, r=100):
    """Sinh dữ liệu theo các kiểu thường dùng trong nghiên cứu Knapsack."""
    rng = np.random.default_rng(seed)
    w = rng.integers(1, r + 1, n)
    if kind == "Uncorrelated":
        v = rng.integers(1, r + 1, n)
    elif kind == "Weakly correlated":
        v = np.maximum(1, w + rng.integers(-(r // 10), r // 10 + 1, n))
    elif kind == "Strongly correlated":
        v = w + r // 10
    elif kind == "Subset-sum":
        v = w.copy()
    else:
        raise ValueError(f"Kiểu dữ liệu không hợp lệ: {kind}")
    capacity = max(1, int(cap_ratio * int(w.sum())))
    return [int(i) for i in v], [int(i) for i in w], capacity


# ---------------------------------------------------------------------------
# THUẬT TOÁN: HÀM GIẢ VÀ HÀM THẬT
# ---------------------------------------------------------------------------
def _fake_run(values, weights, capacity, max_iter, seed, speed):
    """Tạo nghiệm khả thi (greedy) và đường hội tụ giả không giảm."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    w = np.asarray(weights)
    x = np.zeros(len(v), dtype=int)
    total_w = 0
    for i in np.argsort(-v / w):
        if total_w + w[i] <= capacity:
            x[i] = 1
            total_w += w[i]
    best_value = int(v @ x)

    start = best_value * rng.uniform(0.6, 0.75)
    t = np.arange(max_iter)
    curve = start + (best_value - start) * (1 - np.exp(-speed * t / max_iter))
    curve = curve + rng.normal(0, best_value * 0.01, max_iter)
    history = np.maximum.accumulate(np.round(curve)).astype(int)
    history = np.minimum(history, best_value)
    history[-1] = best_value
    return x, best_value, history.tolist()


def fake_run_ga(values, weights, capacity, p):
    return _fake_run(values, weights, capacity, p["max_iter"], p["seed"], speed=4)


def fake_run_woa(values, weights, capacity, p):
    return _fake_run(values, weights, capacity, p["max_iter"], p["seed"], speed=6)


def load_algorithms():
    """Trả về dict {tên: hàm(values, weights, capacity, params)}."""
    if USE_FAKE:
        return {"GA": fake_run_ga, "WOA": fake_run_woa}

    from ga import run_ga
    from woa import run_woa

    def ga(values, weights, capacity, p):
        return run_ga(values, weights, capacity, pop_size=p["pop_size"],
                      max_iter=p["max_iter"], pc=p["pc"], pm=p["pm"], seed=p["seed"])

    def woa(values, weights, capacity, p):
        return run_woa(values, weights, capacity, pop_size=p["pop_size"],
                       max_iter=p["max_iter"], b=p["b"], seed=p["seed"])

    return {"GA": ga, "WOA": woa}


# ---------------------------------------------------------------------------
# HÀM TIỆN ÍCH
# ---------------------------------------------------------------------------
def to_int(text, name):
    try:
        return int(str(text).strip())
    except ValueError:
        raise ValueError(f"{name} phải là số nguyên.") from None


def to_float(text, name):
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{name} phải là số.") from None


def parse_int_list(text, name):
    items = text.replace(",", " ").split()
    if not items:
        raise ValueError(f"{name} đang để trống.")
    return [to_int(s, name) for s in items]


def add_labeled(parent, row, text, widget):
    ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w", pady=2, padx=(0, 6))
    widget.grid(row=row, column=1, sticky="ew", pady=2)
    parent.columnconfigure(1, weight=1)


def set_children_state(frame, enabled):
    for child in frame.winfo_children():
        if isinstance(child, ttk.Label):
            continue
        if isinstance(child, ttk.Combobox):
            child.configure(state="readonly" if enabled else "disabled")
        else:
            child.configure(state="normal" if enabled else "disabled")


# ---------------------------------------------------------------------------
# GIAO DIỆN
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Knapsack 0/1 - GA và WOA")
        self.geometry("1200x740")
        self.minsize(1000, 660)

        self.algorithms = load_algorithms()
        self.result_queue = queue.Queue()
        self.running = False
        self.values, self.weights, self.capacity = example_5()

        self._build_ui()
        self._refresh_data_view()
        self._on_source_change()
        self._draw_plot({})

    # ---------------- bố cục chung ----------------
    def _build_ui(self):
        if USE_FAKE:
            tk.Label(
                self, anchor="w", padx=8, pady=4, bg="#fff3cd", fg="#7a5b00",
                text="CHẾ ĐỘ THỬ: đang dùng KẾT QUẢ GIẢ. "
                     "Đặt USE_FAKE = False trong gui.py khi ga.py và woa.py đã xong.",
            ).pack(fill="x")

        main = ttk.Frame(self, padding=8)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")

        self._build_data_panel(left)
        self._build_algo_panel(left)
        self._build_param_panel(left)
        self._build_run_panel(left)
        self._build_right_panel(right)

    # ---------------- panel dữ liệu ----------------
    def _build_data_panel(self, parent):
        box = ttk.LabelFrame(parent, text="1. Dữ liệu bài toán", padding=8)
        box.pack(fill="x", pady=(0, 8))
        box.columnconfigure(0, weight=1)

        top = ttk.Frame(box)
        top.grid(row=0, column=0, sticky="ew")
        self.source_var = tk.StringVar(value=SOURCES[0])
        cb = ttk.Combobox(top, textvariable=self.source_var, values=SOURCES,
                          state="readonly", width=22)
        add_labeled(top, 0, "Nguồn dữ liệu:", cb)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_source_change())

        # nhóm sinh ngẫu nhiên
        self.gen_frame = ttk.Frame(box)
        self.gen_frame.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.n_var = tk.StringVar(value="20")
        self.kind_var = tk.StringVar(value=DATA_KINDS[0])
        self.ratio_var = tk.StringVar(value=RATIOS[1])
        self.dseed_var = tk.StringVar(value="1")
        add_labeled(self.gen_frame, 0, "Số vật n:", ttk.Entry(self.gen_frame, textvariable=self.n_var))
        add_labeled(self.gen_frame, 1, "Kiểu dữ liệu:", ttk.Combobox(
            self.gen_frame, textvariable=self.kind_var, values=DATA_KINDS, state="readonly"))
        add_labeled(self.gen_frame, 2, "Sức chứa / tổng TL:", ttk.Combobox(
            self.gen_frame, textvariable=self.ratio_var, values=RATIOS, state="readonly"))
        add_labeled(self.gen_frame, 3, "Seed dữ liệu:", ttk.Entry(self.gen_frame, textvariable=self.dseed_var))

        # nhóm nhập tay
        self.manual_frame = ttk.Frame(box)
        self.manual_frame.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        self.vals_var = tk.StringVar()
        self.wts_var = tk.StringVar()
        self.cap_var = tk.StringVar()
        add_labeled(self.manual_frame, 0, "Giá trị v:", ttk.Entry(self.manual_frame, textvariable=self.vals_var))
        add_labeled(self.manual_frame, 1, "Trọng lượng w:", ttk.Entry(self.manual_frame, textvariable=self.wts_var))
        add_labeled(self.manual_frame, 2, "Sức chứa W:", ttk.Entry(self.manual_frame, textvariable=self.cap_var))
        ttk.Label(self.manual_frame, text="(các số cách nhau bởi dấu cách hoặc dấu phẩy)",
                  foreground="gray").grid(row=3, column=0, columnspan=2, sticky="w")

        ttk.Button(box, text="Áp dụng dữ liệu", command=self._apply_data).grid(
            row=3, column=0, sticky="ew", pady=(6, 2))
        self.info_var = tk.StringVar()
        ttk.Label(box, textvariable=self.info_var, foreground="#1a5276").grid(row=4, column=0, sticky="w")

    # ---------------- panel thuật toán ----------------
    def _build_algo_panel(self, parent):
        box = ttk.LabelFrame(parent, text="2. Thuật toán", padding=8)
        box.pack(fill="x", pady=(0, 8))
        self.algo_var = tk.StringVar(value=ALGO_CHOICES[2])
        add_labeled(box, 0, "Chọn:", ttk.Combobox(
            box, textvariable=self.algo_var, values=ALGO_CHOICES, state="readonly"))

    # ---------------- panel tham số ----------------
    def _build_param_panel(self, parent):
        box = ttk.LabelFrame(parent, text="3. Tham số", padding=8)
        box.pack(fill="x", pady=(0, 8))
        self.pop_var = tk.StringVar(value="50")
        self.iter_var = tk.StringVar(value="100")
        self.seed_var = tk.StringVar(value="42")
        self.pc_var = tk.StringVar(value="0.8")
        self.pm_var = tk.StringVar(value="0.01")
        self.b_var = tk.StringVar(value="1.0")

        add_labeled(box, 0, "Kích thước quần thể:", ttk.Entry(box, textvariable=self.pop_var))
        add_labeled(box, 1, "Số vòng lặp:", ttk.Entry(box, textvariable=self.iter_var))
        add_labeled(box, 2, "Seed (để trống = ngẫu nhiên):", ttk.Entry(box, textvariable=self.seed_var))
        ttk.Separator(box).grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        add_labeled(box, 4, "GA - xác suất lai ghép pc:", ttk.Entry(box, textvariable=self.pc_var))
        add_labeled(box, 5, "GA - xác suất đột biến pm:", ttk.Entry(box, textvariable=self.pm_var))
        ttk.Separator(box).grid(row=6, column=0, columnspan=2, sticky="ew", pady=4)
        add_labeled(box, 7, "WOA - hằng số xoắn ốc b:", ttk.Entry(box, textvariable=self.b_var))

    # ---------------- nút chạy ----------------
    def _build_run_panel(self, parent):
        self.run_btn = ttk.Button(parent, text="CHẠY", command=self._on_run)
        self.run_btn.pack(fill="x", ipady=6)
        self.status_var = tk.StringVar(value="Sẵn sàng.")
        ttk.Label(parent, textvariable=self.status_var, foreground="gray").pack(anchor="w", pady=(4, 0))

    # ---------------- vùng bên phải ----------------
    def _build_right_panel(self, parent):
        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        # tab dữ liệu
        tab_data = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_data, text="Dữ liệu")
        tab_data.rowconfigure(0, weight=1)
        tab_data.columnconfigure(0, weight=1)
        cols = ("stt", "w", "v", "ratio")
        self.data_tree = ttk.Treeview(tab_data, columns=cols, show="headings")
        for col, head, width in (("stt", "Vật", 60), ("w", "Trọng lượng wᵢ", 130),
                                 ("v", "Giá trị vᵢ", 130), ("ratio", "vᵢ / wᵢ", 100)):
            self.data_tree.heading(col, text=head)
            self.data_tree.column(col, width=width, anchor="center")
        sb = ttk.Scrollbar(tab_data, orient="vertical", command=self.data_tree.yview)
        self.data_tree.configure(yscrollcommand=sb.set)
        self.data_tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        # tab kết quả
        tab_res = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab_res, text="Kết quả")
        tab_res.columnconfigure(0, weight=1)
        tab_res.rowconfigure(0, weight=3)

        self.fig = Figure(figsize=(6, 3.4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_res)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        cols = ("algo", "value", "weight", "count", "time", "ok")
        self.res_tree = ttk.Treeview(tab_res, columns=cols, show="headings", height=3)
        for col, head, width in (("algo", "Thuật toán", 110), ("value", "Tổng giá trị", 110),
                                 ("weight", "Tổng trọng lượng", 130), ("count", "Số vật chọn", 100),
                                 ("time", "Thời gian (s)", 110), ("ok", "Khả thi", 80)):
            self.res_tree.heading(col, text=head)
            self.res_tree.column(col, width=width, anchor="center")
        self.res_tree.grid(row=1, column=0, sticky="ew", pady=(6, 0))

        self.items_text = tk.Text(tab_res, height=4, wrap="word", state="disabled")
        self.items_text.grid(row=2, column=0, sticky="ew", pady=(6, 0))

    # ---------------- xử lý dữ liệu ----------------
    def _on_source_change(self):
        src = self.source_var.get()
        set_children_state(self.gen_frame, src == SOURCES[1])
        set_children_state(self.manual_frame, src == SOURCES[2])

    def _apply_data(self):
        src = self.source_var.get()
        try:
            if src == SOURCES[0]:
                values, weights, capacity = example_5()
            elif src == SOURCES[1]:
                n = to_int(self.n_var.get(), "Số vật n")
                if not 1 <= n <= 5000:
                    raise ValueError("Số vật n phải nằm trong khoảng 1 đến 5000.")
                seed = to_int(self.dseed_var.get(), "Seed dữ liệu")
                ratio = int(self.ratio_var.get().rstrip("%")) / 100
                values, weights, capacity = generate_data(n, self.kind_var.get(), ratio, seed)
            else:
                values = parse_int_list(self.vals_var.get(), "Giá trị v")
                weights = parse_int_list(self.wts_var.get(), "Trọng lượng w")
                capacity = to_int(self.cap_var.get(), "Sức chứa W")
                if len(values) != len(weights):
                    raise ValueError("Số lượng giá trị và số lượng trọng lượng phải bằng nhau.")
                if min(values) <= 0 or min(weights) <= 0 or capacity <= 0:
                    raise ValueError("Giá trị, trọng lượng và sức chứa phải là số nguyên dương.")
        except ValueError as err:
            messagebox.showerror("Dữ liệu không hợp lệ", str(err))
            return

        self.values, self.weights, self.capacity = values, weights, capacity
        self._refresh_data_view()
        self.notebook.select(0)

    def _refresh_data_view(self):
        self.data_tree.delete(*self.data_tree.get_children())
        for i, (v, w) in enumerate(zip(self.values, self.weights), start=1):
            self.data_tree.insert("", "end", values=(i, w, v, f"{v / w:.2f}"))
        self.info_var.set(f"n = {len(self.values)},  W = {self.capacity},  "
                          f"tổng trọng lượng = {sum(self.weights)}")

    # ---------------- đọc tham số ----------------
    def _read_params(self):
        seed_text = self.seed_var.get().strip()
        p = {
            "pop_size": to_int(self.pop_var.get(), "Kích thước quần thể"),
            "max_iter": to_int(self.iter_var.get(), "Số vòng lặp"),
            "seed": to_int(seed_text, "Seed") if seed_text else None,
            "pc": to_float(self.pc_var.get(), "pc"),
            "pm": to_float(self.pm_var.get(), "pm"),
            "b": to_float(self.b_var.get(), "b"),
        }
        if p["pop_size"] < 2:
            raise ValueError("Kích thước quần thể phải từ 2 trở lên.")
        if p["max_iter"] < 1:
            raise ValueError("Số vòng lặp phải từ 1 trở lên.")
        if not 0 <= p["pc"] <= 1:
            raise ValueError("pc phải nằm trong khoảng [0, 1].")
        if not 0 <= p["pm"] <= 1:
            raise ValueError("pm phải nằm trong khoảng [0, 1].")
        if p["b"] <= 0:
            raise ValueError("b phải lớn hơn 0.")
        return p

    # ---------------- chạy thuật toán (luồng riêng) ----------------
    def _on_run(self):
        if self.running:
            return
        try:
            params = self._read_params()
        except ValueError as err:
            messagebox.showerror("Tham số không hợp lệ", str(err))
            return

        choice = self.algo_var.get()
        names = ["GA", "WOA"] if choice == ALGO_CHOICES[2] else [choice]
        data = (list(self.values), list(self.weights), self.capacity)

        self.running = True
        self.run_btn.configure(state="disabled")
        self.status_var.set("Đang chạy...")
        threading.Thread(target=self._worker, args=(names, data, params), daemon=True).start()
        self.after(100, self._poll_queue)

    def _worker(self, names, data, params):
        values, weights, capacity = data
        results = {}
        try:
            for name in names:
                start = time.perf_counter()
                x, value, history = self.algorithms[name](values, weights, capacity, params)
                results[name] = {"x": x, "value": value, "history": history,
                                 "time": time.perf_counter() - start}
            self.result_queue.put(("ok", results))
        except Exception as err:  # hiển thị lỗi của thuật toán lên giao diện
            self.result_queue.put(("error", f"{type(err).__name__}: {err}"))

    def _poll_queue(self):
        try:
            kind, payload = self.result_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_queue)
            return

        self.running = False
        self.run_btn.configure(state="normal")
        if kind == "error":
            self.status_var.set("Có lỗi khi chạy.")
            messagebox.showerror("Lỗi khi chạy thuật toán", payload)
        else:
            self.status_var.set("Chạy xong.")
            self._show_results(payload)

    # ---------------- hiển thị kết quả ----------------
    def _show_results(self, results):
        self.res_tree.delete(*self.res_tree.get_children())
        w = np.asarray(self.weights)
        lines = []
        for name, res in results.items():
            x = np.asarray(res["x"]).astype(int)
            total_w = int(w @ x)
            feasible = total_w <= self.capacity
            chosen = [i + 1 for i in np.flatnonzero(x)]
            self.res_tree.insert("", "end", values=(
                name, res["value"], total_w, len(chosen), f"{res['time']:.4f}",
                "Có" if feasible else "KHÔNG"))
            shown = ", ".join(map(str, chosen[:40]))
            if len(chosen) > 40:
                shown += f", ... (tổng cộng {len(chosen)} vật)"
            lines.append(f"{name}: vật {shown}")

        self.items_text.configure(state="normal")
        self.items_text.delete("1.0", "end")
        self.items_text.insert("1.0", "\n".join(lines))
        self.items_text.configure(state="disabled")

        self._draw_plot(results)
        self.notebook.select(1)

    def _draw_plot(self, results):
        self.ax.clear()
        for name, res in results.items():
            hist = res["history"]
            self.ax.plot(range(1, len(hist) + 1), hist, label=name)
        self.ax.set_title("Đường hội tụ")
        self.ax.set_xlabel("Vòng lặp")
        self.ax.set_ylabel("Giá trị tốt nhất")
        self.ax.grid(True, alpha=0.3)
        if results:
            self.ax.legend()
        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    App().mainloop()