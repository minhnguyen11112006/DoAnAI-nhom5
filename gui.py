import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ga import run_ga
from generator import (CAPACITY_LOOSE, CAPACITY_TIGHT, generate_instance,
                       get_example_5)
from visualize import GA_COLOR, WOA_COLOR, plot_convergence
from woa import run_woa

try:  # baseline.py là của TV3; chưa có thì giao diện vẫn chạy, chỉ thiếu mốc đối chiếu
    from baseline import solve_dp, solve_greedy
except ImportError:
    solve_dp = solve_greedy = None

# ---------------------------------------------------------------------------
# HẰNG SỐ
# ---------------------------------------------------------------------------
SOURCES = ["Ví dụ 5 vật", "Sinh ngẫu nhiên", "Nhập tay"]
# Tên hiển thị -> tên kiểu dữ liệu của generator.INSTANCE_TYPES
KIND_LABELS = {
    "Uncorrelated": "uncorrelated",
    "Weakly correlated": "weakly_correlated",
    "Strongly correlated": "strongly_correlated",
    "Subset-sum": "subset_sum",
}
RATIO_LABELS = {
    "25% (chặt)": CAPACITY_TIGHT,
    "50%": 0.5,
    "75% (rộng)": CAPACITY_LOOSE,
}
ALGO_CHOICES = ["GA", "WOA", "So sánh GA và WOA"]
MAX_N = 5000

GREEDY_KEY = "Greedy (mốc)"
DP_KEY = "DP (tối ưu)"
DP_LIMIT = 20_000_000  # bỏ qua DP nếu n * W vượt ngưỡng này, tránh chờ quá lâu


# ---------------------------------------------------------------------------
# HÀM TIỆN ÍCH ĐỌC GIÁ TRỊ NHẬP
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


# ---------------------------------------------------------------------------
# HÀM THUẦN: DỮ LIỆU, THAM SỐ, CHẠY THUẬT TOÁN
# ---------------------------------------------------------------------------
def build_data(source, raw):
    """Tạo (values, weights, capacity) từ nguồn dữ liệu đã chọn.

    raw là dict các chuỗi nhập: n, kind, ratio, data_seed, values, weights, capacity.
    Ném ValueError (thông báo tiếng Việt) nếu dữ liệu không hợp lệ.
    """
    if source == SOURCES[0]:
        values, weights, capacity = get_example_5()
    elif source == SOURCES[1]:
        n = to_int(raw["n"], "Số vật n")
        if not 1 <= n <= MAX_N:
            raise ValueError(f"Số vật n phải nằm trong khoảng 1 đến {MAX_N}.")
        seed_text = raw["data_seed"].strip()
        seed = to_int(seed_text, "Seed dữ liệu") if seed_text else None
        values, weights, capacity = generate_instance(
            n, KIND_LABELS[raw["kind"]], capacity_ratio=RATIO_LABELS[raw["ratio"]],
            seed=seed)
    else:
        values = parse_int_list(raw["values"], "Giá trị v")
        weights = parse_int_list(raw["weights"], "Trọng lượng w")
        capacity = to_int(raw["capacity"], "Sức chứa W")
        if len(values) != len(weights):
            raise ValueError("Số lượng giá trị và số lượng trọng lượng phải bằng nhau.")
        if min(values) <= 0 or min(weights) <= 0 or capacity <= 0:
            raise ValueError("Giá trị, trọng lượng và sức chứa phải là số nguyên dương.")
    return ([int(v) for v in values], [int(w) for w in weights], int(capacity))


def read_params(raw):
    """Đọc và kiểm tra tham số thuật toán. Ném ValueError nếu sai."""
    seed_text = raw["seed"].strip()
    p = {
        "pop_size": to_int(raw["pop_size"], "Kích thước quần thể"),
        "max_iter": to_int(raw["max_iter"], "Số vòng lặp"),
        "seed": to_int(seed_text, "Seed") if seed_text else None,
        "pc": to_float(raw["pc"], "pc"),
        "pm": to_float(raw["pm"], "pm"),
        "b": to_float(raw["b"], "b"),
    }
    if p["pop_size"] < 2:
        raise ValueError("Kích thước quần thể phải từ 2 trở lên.")
    if p["max_iter"] < 1:
        raise ValueError("Số vòng lặp phải từ 1 trở lên.")
    if not 0 <= p["pc"] <= 1:
        raise ValueError("pc phải nằm trong khoảng [0, 1].")
    if not 0 <= p["pm"] <= 1:
        raise ValueError("pm phải nằm trong khoảng [0, 1].")
    if not 0 <= p["b"] <= 100:
        raise ValueError("b phải nằm trong khoảng [0, 100].")
    return p


def call_algorithm(name, values, weights, capacity, p):
    """Gọi đúng hàm theo chữ ký đã thống nhất của nhóm."""
    if name == "GA":
        return run_ga(values, weights, capacity, pop_size=p["pop_size"],
                      max_iter=p["max_iter"], pc=p["pc"], pm=p["pm"], seed=p["seed"])
    if name == "WOA":
        return run_woa(values, weights, capacity, pop_size=p["pop_size"],
                       max_iter=p["max_iter"], b=p["b"], seed=p["seed"])
    raise ValueError(f"Thuật toán không tồn tại: {name}")


def compute_reference(values, weights, capacity):
    """Tính nghiệm đối chiếu bằng Greedy và DP (nếu baseline.py có sẵn).

    Trả về (reference, notes): reference là dict {tên: {"x", "value", "time"}},
    notes là các ghi chú (lý do bỏ qua, lỗi...). Lỗi ở đây không làm hỏng kết
    quả của GA và WOA.
    """
    reference, notes = {}, []
    if solve_greedy is None or solve_dp is None:
        return reference, ["Chưa có baseline.py (solve_greedy, solve_dp), bỏ qua mốc đối chiếu."]

    try:
        start = time.perf_counter()
        x, value = solve_greedy(values, weights, capacity)
        reference[GREEDY_KEY] = {"x": np.asarray(x), "value": int(value),
                                 "time": time.perf_counter() - start}
    except Exception as err:  # noqa: BLE001 - hiển thị lên giao diện
        notes.append(f"Không chạy được Greedy: {err}")

    if len(values) * capacity > DP_LIMIT:
        notes.append(f"Bỏ qua DP vì n×W = {len(values) * capacity:,} vượt ngưỡng "
                     f"{DP_LIMIT:,} (chạy quá lâu).")
    else:
        try:
            start = time.perf_counter()
            _, value = solve_dp(values, weights, capacity, return_solution=False)
            reference[DP_KEY] = {"x": None, "value": int(value),
                                 "time": time.perf_counter() - start}
        except Exception as err:  # noqa: BLE001
            notes.append(f"Không chạy được DP: {err}")
    return reference, notes


def run_experiment(names, data, params, with_reference=True):
    """Chạy các thuật toán trong `names` rồi (tùy chọn) tính mốc đối chiếu.

    Hàm này KHÔNG đụng tới Tkinter nên chạy được trong luồng riêng.
    Trả về (results, reference, notes).
    """
    values = np.asarray(data[0], dtype=np.int64)
    weights = np.asarray(data[1], dtype=np.int64)
    capacity = int(data[2])

    results = {}
    for name in names:
        start = time.perf_counter()
        x, value, history = call_algorithm(name, values, weights, capacity, params)
        results[name] = {"x": np.asarray(x), "value": int(value),
                         "history": [int(h) for h in history],
                         "time": time.perf_counter() - start}

    reference, notes = {}, []
    if with_reference:
        reference, notes = compute_reference(values, weights, capacity)
    return results, reference, notes


def build_rows(results, reference, weights, capacity):
    """Tạo các dòng của bảng kết quả:
    (tên, giá trị, trọng lượng, số vật, thời gian, gap %, khả thi)."""
    weights = np.asarray(weights, dtype=np.int64)
    optimum = reference.get(DP_KEY, {}).get("value")

    def make_row(name, res):
        gap = "-"
        if optimum:
            gap = f"{(optimum - res['value']) / optimum * 100:.2f}"
        x = res.get("x")
        if x is None:
            total_w, count, ok = "-", "-", "-"
        else:
            x = np.asarray(x).astype(int)
            w = int(weights @ x)
            total_w, count = w, int(x.sum())
            ok = "Có" if w <= capacity else "KHÔNG"
        return (name, res["value"], total_w, count, f"{res['time']:.4f}", gap, ok)

    rows = [make_row(name, res) for name, res in results.items()]
    rows += [make_row(name, res) for name, res in reference.items()]
    return rows


def format_chosen(x, limit=40):
    chosen = [int(i) + 1 for i in np.flatnonzero(np.asarray(x))]
    text = ", ".join(map(str, chosen[:limit]))
    if len(chosen) > limit:
        text += f", ... (tổng cộng {len(chosen)} vật)"
    return text or "(không chọn vật nào)"


# ---------------------------------------------------------------------------
# HÀM GIÚP DỰNG GIAO DIỆN
# ---------------------------------------------------------------------------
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
        self.geometry("1240x760")
        self.minsize(1040, 680)

        self.result_queue = queue.Queue()
        self.running = False
        self.values, self.weights, self.capacity = build_data(SOURCES[0], {})

        self._build_ui()
        self._refresh_data_view()
        self._on_source_change()
        self._draw_plot({}, {})

    # ---------------- bố cục chung ----------------
    def _build_ui(self):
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

        # nhóm sinh ngẫu nhiên (generator.generate_instance)
        self.gen_frame = ttk.Frame(box)
        self.gen_frame.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.n_var = tk.StringVar(value="20")
        self.kind_var = tk.StringVar(value=list(KIND_LABELS)[0])
        self.ratio_var = tk.StringVar(value="50%")
        self.dseed_var = tk.StringVar(value="1")
        add_labeled(self.gen_frame, 0, "Số vật n:", ttk.Entry(self.gen_frame, textvariable=self.n_var))
        add_labeled(self.gen_frame, 1, "Kiểu dữ liệu:", ttk.Combobox(
            self.gen_frame, textvariable=self.kind_var, values=list(KIND_LABELS), state="readonly"))
        add_labeled(self.gen_frame, 2, "Sức chứa / tổng TL:", ttk.Combobox(
            self.gen_frame, textvariable=self.ratio_var, values=list(RATIO_LABELS), state="readonly"))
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

        self.apply_btn = ttk.Button(box, text="Áp dụng dữ liệu", command=self._apply_data)
        self.apply_btn.grid(row=3, column=0, sticky="ew", pady=(6, 2))
        self.info_var = tk.StringVar()
        ttk.Label(box, textvariable=self.info_var, foreground="#1a5276").grid(row=4, column=0, sticky="w")

    # ---------------- panel thuật toán ----------------
    def _build_algo_panel(self, parent):
        box = ttk.LabelFrame(parent, text="2. Thuật toán", padding=8)
        box.pack(fill="x", pady=(0, 8))
        self.algo_var = tk.StringVar(value=ALGO_CHOICES[2])
        add_labeled(box, 0, "Chọn:", ttk.Combobox(
            box, textvariable=self.algo_var, values=ALGO_CHOICES, state="readonly"))
        self.ref_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Đối chiếu với Greedy và DP (tối ưu)",
                        variable=self.ref_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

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
        add_labeled(box, 2, "Seed (trống = ngẫu nhiên):", ttk.Entry(box, textvariable=self.seed_var))
        ttk.Separator(box).grid(row=3, column=0, columnspan=2, sticky="ew", pady=4)
        add_labeled(box, 4, "GA - xác suất lai ghép pc:", ttk.Entry(box, textvariable=self.pc_var))
        add_labeled(box, 5, "GA - xác suất đột biến pm:", ttk.Entry(box, textvariable=self.pm_var))
        ttk.Separator(box).grid(row=6, column=0, columnspan=2, sticky="ew", pady=4)
        add_labeled(box, 7, "WOA - hằng số xoắn ốc b:", ttk.Entry(box, textvariable=self.b_var))

    # ---------------- nút chạy ----------------
    def _build_run_panel(self, parent):
        self.run_btn = ttk.Button(parent, text="CHẠY", command=self._on_run)
        self.run_btn.pack(fill="x", ipady=6)
        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.pack(fill="x", pady=(6, 0))
        self.status_var = tk.StringVar(value="Sẵn sàng.")
        ttk.Label(parent, textvariable=self.status_var, foreground="gray",
                  wraplength=300, justify="left").pack(anchor="w", pady=(4, 0))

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

        self.fig = Figure(figsize=(6, 3.4), dpi=100, layout="constrained")
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_res)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        cols = ("algo", "value", "weight", "count", "time", "gap", "ok")
        self.res_tree = ttk.Treeview(tab_res, columns=cols, show="headings", height=4)
        for col, head, width in (("algo", "Thuật toán", 110), ("value", "Tổng giá trị", 100),
                                 ("weight", "Tổng trọng lượng", 120), ("count", "Số vật chọn", 90),
                                 ("time", "Thời gian (s)", 100), ("gap", "Gap so với DP (%)", 120),
                                 ("ok", "Khả thi", 70)):
            self.res_tree.heading(col, text=head)
            self.res_tree.column(col, width=width, anchor="center")
        self.res_tree.grid(row=1, column=0, sticky="ew", pady=(6, 0))

        self.items_text = tk.Text(tab_res, height=5, wrap="word", state="disabled")
        self.items_text.grid(row=2, column=0, sticky="ew", pady=(6, 0))

    # ---------------- xử lý dữ liệu ----------------
    def _on_source_change(self):
        src = self.source_var.get()
        set_children_state(self.gen_frame, src == SOURCES[1])
        set_children_state(self.manual_frame, src == SOURCES[2])

    def _apply_data(self):
        raw = {
            "n": self.n_var.get(), "kind": self.kind_var.get(),
            "ratio": self.ratio_var.get(), "data_seed": self.dseed_var.get(),
            "values": self.vals_var.get(), "weights": self.wts_var.get(),
            "capacity": self.cap_var.get(),
        }
        try:
            data = build_data(self.source_var.get(), raw)
        except ValueError as err:
            messagebox.showerror("Dữ liệu không hợp lệ", str(err))
            return
        self.values, self.weights, self.capacity = data
        self._refresh_data_view()
        self.notebook.select(0)

    def _refresh_data_view(self):
        self.data_tree.delete(*self.data_tree.get_children())
        for i, (v, w) in enumerate(zip(self.values, self.weights), start=1):
            self.data_tree.insert("", "end", values=(i, w, v, f"{v / w:.2f}"))
        self.info_var.set(f"n = {len(self.values)},  W = {self.capacity},  "
                          f"tổng trọng lượng = {sum(self.weights)}")

    # ---------------- chạy thuật toán (luồng riêng) ----------------
    def _on_run(self):
        if self.running:
            return
        raw = {"pop_size": self.pop_var.get(), "max_iter": self.iter_var.get(),
               "seed": self.seed_var.get(), "pc": self.pc_var.get(),
               "pm": self.pm_var.get(), "b": self.b_var.get()}
        try:
            params = read_params(raw)
        except ValueError as err:
            messagebox.showerror("Tham số không hợp lệ", str(err))
            return

        choice = self.algo_var.get()
        names = ["GA", "WOA"] if choice == ALGO_CHOICES[2] else [choice]
        data = (list(self.values), list(self.weights), self.capacity)
        with_ref = self.ref_var.get()

        self._set_running(True)
        threading.Thread(target=self._worker, args=(names, data, params, with_ref),
                         daemon=True).start()
        self.after(100, self._poll_queue)

    def _set_running(self, running):
        self.running = running
        state = "disabled" if running else "normal"
        self.run_btn.configure(state=state)
        self.apply_btn.configure(state=state)
        if running:
            self.status_var.set("Đang chạy... (có thể mất một lúc với bài toán lớn)")
            self.progress.start(12)
        else:
            self.progress.stop()

    def _worker(self, names, data, params, with_ref):
        """Chạy ở luồng phụ: tuyệt đối không gọi widget Tkinter ở đây."""
        try:
            outcome = run_experiment(names, data, params, with_ref)
            self.result_queue.put(("ok", (*outcome, data)))
        except Exception as err:  # noqa: BLE001 - báo lỗi của thuật toán lên giao diện
            traceback.print_exc()  # in chi tiết ra terminal để dễ debug
            self.result_queue.put(("error", f"{type(err).__name__}: {err}"))

    def _poll_queue(self):
        try:
            kind, payload = self.result_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_queue)
            return

        self._set_running(False)
        if kind == "error":
            self.status_var.set("Có lỗi khi chạy.")
            messagebox.showerror("Lỗi khi chạy thuật toán", payload)
        else:
            self.status_var.set("Chạy xong.")
            self._show_results(*payload)

    # ---------------- hiển thị kết quả ----------------
    def _show_results(self, results, reference, notes, data):
        values, weights, capacity = data
        self.res_tree.delete(*self.res_tree.get_children())
        for row in build_rows(results, reference, weights, capacity):
            self.res_tree.insert("", "end", values=row)

        lines = [f"{name}: vật {format_chosen(res['x'])}" for name, res in results.items()]
        lines += [f"Lưu ý: {note}" for note in notes]
        self.items_text.configure(state="normal")
        self.items_text.delete("1.0", "end")
        self.items_text.insert("1.0", "\n".join(lines))
        self.items_text.configure(state="disabled")

        self._draw_plot(results, reference)
        self.notebook.select(1)

    def _draw_plot(self, results, reference):
        optimum = reference.get(DP_KEY, {}).get("value")
        if "GA" in results and "WOA" in results:
            # visualize.plot_convergence vẽ thẳng vào trục của giao diện
            plot_convergence(results["GA"]["history"], results["WOA"]["history"],
                             optimal_value=optimum, ax=self.ax)
        else:
            self.ax.clear()
            for name, color in (("GA", GA_COLOR), ("WOA", WOA_COLOR)):
                if name in results:
                    hist = results[name]["history"]
                    self.ax.plot(range(1, len(hist) + 1), hist, label=name,
                                 color=color, linewidth=2)
            if optimum is not None and results:
                self.ax.axhline(optimum, color="#64748B", linestyle="--",
                                linewidth=1.5, label="Tối ưu (DP)")
            self.ax.set_title("Đường hội tụ", fontweight="bold")
            self.ax.set_xlabel("Vòng lặp")
            self.ax.set_ylabel("Giá trị tốt nhất")
            self.ax.grid(alpha=0.25)
            if results:
                self.ax.legend()
        self.canvas.draw()


if __name__ == "__main__":
    App().mainloop()