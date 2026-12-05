"""Chạy thực nghiệm hàng loạt cho GA và WOA, xuất CSV và hình. Phụ trách: Vũ.

File này hiện thực mục 3.1 "Các tình huống" trong Project_outline.docx và tạo
toàn bộ số liệu cho mục 3.2 "Phân tích và đánh giá".

Hai nhóm thực nghiệm
--------------------
1. **Thực nghiệm chính** (``experiment = "main"``): tổ hợp đầy đủ ba trục tình
   huống của outline, với tham số mặc định đã chốt trong Project_integrate.docx:

   - Kích thước n: nhỏ (10, 20), vừa (50, 100), lớn (200, 1000) — SIZE_GROUPS.
   - Kiểu dữ liệu: uncorrelated, weakly / strongly correlated, subset-sum.
   - Sức chứa: chặt (W = 25% tổng trọng lượng) và rộng (W = 75%).

   Tổng cộng 6 x 4 x 2 = 48 bộ dữ liệu.

2. **Độ nhạy tham số** (``experiment = "sensitivity"``): trục thứ tư của outline.
   Giữ cố định bộ dữ liệu (n = 100, sức chứa chặt, một bộ dễ và một bộ khó), mỗi
   lần chỉ đổi **một** tham số, các tham số còn lại giữ mặc định: pop_size,
   max_iter (cả hai thuật toán), pm (chỉ GA), b (chỉ WOA).

Cách chạy mỗi cấu hình
---------------------
- Chạy ``N_RUNS = 30`` lần độc lập; lần thứ r dùng ``seed = BASE_SEED + r``.
  Cùng seed thì cùng kết quả, nên ai chạy lại cũng ra đúng số liệu trong báo cáo.
- Dữ liệu được sinh bằng một seed **riêng** (DATA_SEED), không trộn với seed của
  thuật toán — đúng lưu ý trong docstring của generate_instance().
- GA và WOA luôn dùng **cùng pop_size và max_iter** (quy ước 3), nên cả hai đánh
  giá đúng pop_size * (max_iter + 1) nghiệm: so sánh công bằng theo chi phí.
- Hai thuật toán được chạy **xen kẽ** (GA lần 0, WOA lần 0, GA lần 1, ...) chứ
  không chạy hết GA rồi mới tới WOA. Nhờ vậy nếu máy chậm dần (nóng máy, chương
  trình khác chen vào) thì ảnh hưởng chia đều cho cả hai, số đo thời gian không
  bị lệch về một phía.
- Mốc so sánh: nghiệm tối ưu của DP. Nếu bảng DP quá lớn (DPTooLargeError) thì
  dùng **best-known** = giá trị tốt nhất từng thấy (mọi lần chạy GA, WOA và
  Greedy), cột ``ref_type`` ghi rõ đang dùng mốc nào.

Các file kết quả (trong thư mục results/)
----------------------------------------
- ``instances.csv``   mỗi dòng một bộ dữ liệu: tham số sinh, W, giá trị DP/Greedy.
- ``runs.csv``        mỗi dòng **một lần chạy**: giá trị, thời gian, gap... Có sẵn
                      các cột ``algorithm``, ``best_value``, ``runtime`` mà
                      visualize.plot_from_csv() cần (sau khi lọc một cấu hình).
- ``summary.csv``     mỗi dòng một (cấu hình, thuật toán): best, mean, worst, std,
                      thời gian, gap, tỉ lệ chạm tối ưu, p-value so với thuật toán kia.
- ``overall_tests.csv`` kiểm định Wilcoxon trên toàn bộ 48 bộ dữ liệu.
- ``histories/*.npz`` đường hội tụ của từng lần chạy, mảng (N_RUNS, max_iter)
                      cho mỗi thuật toán — đưa thẳng vào visualize.plot_convergence().
- ``figures/``        hình hội tụ, boxplot, thời gian cho từng bộ dữ liệu.
- ``environment.json`` phiên bản Python, thư viện, cấu hình máy — cho mục 3.1.

Cách dùng
---------
    python experiment.py --quick          # chạy thử nhanh (~1 phút) để soát lỗi
    python experiment.py                  # chạy chính thức: main + sensitivity
    python experiment.py --only main      # chỉ chạy thực nghiệm chính
    python experiment.py --plots-only     # vẽ lại hình từ kết quả đã có

Mọi hàm trong file đều **không in ra màn hình** (quy ước 5); tiến độ được báo
qua tham số ``progress`` để GUI cũng có thể gọi lại. Chỉ main() mới in.
"""
import argparse
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from baseline import DPTooLargeError, solve_dp, solve_greedy
from ga import run_ga
from generator import (
    CAPACITY_LOOSE,
    CAPACITY_TIGHT,
    DEFAULT_DATA_RANGE,
    EXAMPLE_5_OPTIMAL_VALUE,
    INSTANCE_TYPES,
    SIZE_GROUPS,
    generate_instance,
    get_example_5,
    instance_name,
)
from knapsack import is_feasible, total_weight, validate_instance
from woa import run_woa

__all__ = [
    "N_RUNS",
    "BASE_SEED",
    "DATA_SEED",
    "DEFAULT_PARAMS",
    "ALGORITHMS",
    "SENSITIVITY_GRID",
    "main_instances",
    "sensitivity_plan",
    "load_instance",
    "reference_values",
    "run_once",
    "run_config",
    "sanity_check",
    "summarize",
    "overall_tests",
    "run_experiment",
    "load_histories",
    "make_figures",
]

# ---------------------------------------------------------------------------
# Cấu hình thực nghiệm
# ---------------------------------------------------------------------------

# Số lần chạy độc lập cho mỗi cấu hình (outline mục 3.1). 30 là mức phổ biến
# trong các bài báo metaheuristic, đủ để tính std và kiểm định phi tham số.
N_RUNS = 30

# Lần chạy thứ r dùng seed = BASE_SEED + r cho thuật toán.
BASE_SEED = 0

# Seed sinh dữ liệu, tách riêng khỏi seed thuật toán.
DATA_SEED = 2026

# Tham số mặc định, khớp chữ ký run_ga/run_woa trong Project_integrate.docx.
DEFAULT_PARAMS = {"pop_size": 50, "max_iter": 100, "pc": 0.8, "pm": 0.01, "b": 1.0}

ALGORITHMS = ("GA", "WOA")

# Tham số nào thuộc thuật toán nào: dùng để chỉ truyền đúng tham số cho mỗi hàm
# và để ghi NaN vào CSV ở cột không áp dụng (vd. cột pm của WOA).
_ALGO_PARAMS = {
    "GA": ("pop_size", "max_iter", "pc", "pm"),
    "WOA": ("pop_size", "max_iter", "b"),
}

# Trục "tham số" của outline: mỗi lần đổi một tham số, còn lại giữ mặc định.
# Giá trị mặc định cũng nằm trong mỗi dãy để mỗi đường độ nhạy tự đủ điểm; các
# lần chạy trùng nhau được dùng lại từ bộ nhớ đệm chứ không chạy lại.
SENSITIVITY_GRID = {
    "pop_size": ((10, 20, 50, 100), ("GA", "WOA")),
    "max_iter": ((50, 100, 200, 400), ("GA", "WOA")),
    "pm": ((0.001, 0.005, 0.01, 0.02, 0.05), ("GA",)),
    "b": ((0.5, 1.0, 1.5, 2.0), ("WOA",)),
}

# Bộ dữ liệu dùng cho độ nhạy: cùng cỡ n=100, sức chứa chặt, một kiểu dễ
# (uncorrelated) và một kiểu khó (strongly_correlated) để xem tham số có ảnh
# hưởng khác nhau theo độ khó hay không.
SENSITIVITY_N = 100
SENSITIVITY_TYPES = ("uncorrelated", "strongly_correlated")
SENSITIVITY_CAPACITY = CAPACITY_TIGHT


# ---------------------------------------------------------------------------
# Lập danh sách cấu hình
# ---------------------------------------------------------------------------

def _make_spec(n, instance_type, capacity_ratio, data_range=DEFAULT_DATA_RANGE,
               seed=DATA_SEED):
    """Đặc tả một bộ dữ liệu: đủ tham số để generate_instance() sinh lại nó."""
    return {
        "instance": instance_name(n, instance_type, capacity_ratio, data_range, seed),
        "n": int(n),
        "instance_type": instance_type,
        "capacity_ratio": float(capacity_ratio),
        "data_range": int(data_range),
        "data_seed": seed,
    }


def main_instances(sizes=None, types=INSTANCE_TYPES,
                   capacity_ratios=(CAPACITY_TIGHT, CAPACITY_LOOSE),
                   data_range=DEFAULT_DATA_RANGE, data_seed=DATA_SEED):
    """Danh sách bộ dữ liệu của thực nghiệm chính: tích Descartes ba trục tình huống.

    Tham số:
        sizes: các giá trị n; None thì lấy mọi cỡ trong SIZE_GROUPS (10..1000).
        types, capacity_ratios: các kiểu dữ liệu và mức sức chứa.

    Trả về:
        list[dict], mỗi phần tử là một đặc tả bộ dữ liệu (xem _make_spec).
    """
    if sizes is None:
        sizes = sorted({n for group in SIZE_GROUPS.values() for n in group})
    return [
        _make_spec(n, kieu, ratio, data_range, data_seed)
        for n in sizes
        for kieu in types
        for ratio in capacity_ratios
    ]


def sensitivity_plan(grid=None, n=SENSITIVITY_N, types=SENSITIVITY_TYPES,
                     capacity_ratio=SENSITIVITY_CAPACITY, data_seed=DATA_SEED):
    """Danh sách cấu hình cho thực nghiệm độ nhạy tham số.

    Trả về:
        list[dict] với các khóa: spec (bộ dữ liệu), param (tên tham số đang xét),
        param_value, algorithms (thuật toán áp dụng), params (đủ bộ tham số).
    """
    grid = SENSITIVITY_GRID if grid is None else grid
    plan = []
    for kieu in types:
        spec = _make_spec(n, kieu, capacity_ratio, seed=data_seed)
        for param, (values, algorithms) in grid.items():
            for value in values:
                params = dict(DEFAULT_PARAMS)
                params[param] = value
                plan.append({
                    "spec": spec,
                    "param": param,
                    "param_value": value,
                    "algorithms": tuple(algorithms),
                    "params": params,
                })
    return plan


def load_instance(spec):
    """Sinh (values, weights, capacity) từ một đặc tả bộ dữ liệu.

    Đặc tả có ``instance == "example_5"`` trả về ví dụ 5 vật của báo cáo.
    """
    if spec["instance"] == "example_5":
        return validate_instance(*get_example_5())
    return generate_instance(
        spec["n"], spec["instance_type"], spec["capacity_ratio"],
        spec["data_range"], spec["data_seed"],
    )


# ---------------------------------------------------------------------------
# Chạy thuật toán
# ---------------------------------------------------------------------------

def reference_values(values, weights, capacity):
    """Tính hai mốc đối chứng cho một bộ dữ liệu: DP (tối ưu) và Greedy.

    DP chỉ chạy **một lần cho mỗi bộ dữ liệu** (không phải mỗi lần chạy GA/WOA),
    và chỉ cần giá trị nên dùng return_solution=False để tiết kiệm bộ nhớ.

    Trả về:
        dict: dp_value (None nếu bảng DP quá lớn), dp_time, greedy_value,
        greedy_time (giây).
    """
    t0 = time.perf_counter()
    try:
        _, dp_value = solve_dp(values, weights, capacity, return_solution=False)
    except DPTooLargeError:
        dp_value = None
    dp_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, greedy_value = solve_greedy(values, weights, capacity)
    greedy_time = time.perf_counter() - t0

    return {
        "dp_value": dp_value,
        "dp_time": dp_time,
        "greedy_value": int(greedy_value),
        "greedy_time": greedy_time,
    }


def run_once(algorithm, values, weights, capacity, params, seed):
    """Chạy một thuật toán một lần, đo thời gian và kiểm tra lại kết quả.

    Thời gian chỉ đo đúng lời gọi run_ga/run_woa (time.perf_counter, đồng hồ có
    độ phân giải cao nhất của Python), không tính phần ghi CSV hay kiểm tra.

    Kết quả được **kiểm tra độc lập** ở đây chứ không tin suông: nghiệm phải khả
    thi (quy ước 1), giá trị báo về phải khớp nghiệm, history phải dài max_iter
    và không giảm. Một lỗi ở GA/WOA sẽ làm thực nghiệm dừng ngay, thay vì âm
    thầm đưa số liệu sai vào báo cáo.

    Trả về:
        (record, history): record là dict các số đo, history là np.ndarray.

    Ngoại lệ:
        ValueError nếu algorithm không hợp lệ.
        AssertionError nếu kết quả của thuật toán vi phạm quy ước chung.
    """
    if algorithm == "GA":
        func = run_ga
    elif algorithm == "WOA":
        func = run_woa
    else:
        raise ValueError(f"algorithm phải là một trong {ALGORITHMS}, nhận được {algorithm!r}.")

    kwargs = {k: params[k] for k in _ALGO_PARAMS[algorithm]}

    t0 = time.perf_counter()
    best_x, best_value, history = func(values, weights, capacity, seed=seed, **kwargs)
    runtime = time.perf_counter() - t0

    best_x = np.asarray(best_x)
    history = np.asarray(history, dtype=np.int64)
    weight = total_weight(best_x, weights)
    max_iter = int(params["max_iter"])

    assert is_feasible(best_x, weights, capacity), (
        f"{algorithm} trả về nghiệm vượt sức chứa ({weight} > {capacity}), seed={seed}"
    )
    assert int(values @ best_x) == int(best_value), (
        f"{algorithm} báo best_value={best_value} nhưng nghiệm có giá trị {int(values @ best_x)}"
    )
    assert history.size == max_iter, (
        f"{algorithm} trả history dài {history.size}, cần đúng max_iter={max_iter}"
    )
    assert np.all(np.diff(history) >= 0), f"history của {algorithm} bị giảm, seed={seed}"
    assert history[-1] == best_value, f"history[-1] của {algorithm} khác best_value"

    # Thế hệ đầu tiên đạt giá trị cuối cùng (đánh số từ 1): đo tốc độ hội tụ.
    # Ví dụ = 1 nghĩa là ngay sau vòng lặp đầu đã có nghiệm tốt nhất của lần chạy.
    iter_to_best = int(np.argmax(history >= best_value)) + 1

    record = {
        "algorithm": algorithm,
        "seed": int(seed),
        "best_value": int(best_value),
        "total_weight": int(weight),
        "n_selected": int(best_x.sum()),
        "runtime": runtime,
        "iter_to_best": iter_to_best,
    }
    return record, history


def run_config(values, weights, capacity, algorithms, params, n_runs=N_RUNS,
               base_seed=BASE_SEED, cache=None):
    """Chạy một cấu hình n_runs lần cho mỗi thuật toán, xen kẽ giữa các thuật toán.

    Tham số:
        cache: dict tùy chọn để dùng lại kết quả của những lần chạy đã có (cùng
            thuật toán, cùng tham số, cùng seed). Thuật toán tất định theo seed
            nên kết quả y hệt; chỉ dùng trong thực nghiệm độ nhạy, nơi điểm mặc
            định xuất hiện ở cả bốn dãy tham số. Khóa phải gồm cả bộ dữ liệu, nên
            hàm gọi chịu trách nhiệm đặt prefix (xem run_experiment).

    Trả về:
        (records, histories): records là list[dict] (thêm cột "run"),
        histories là dict {algorithm: np.ndarray (n_runs, max_iter)}.
    """
    records = []
    histories = {alg: [] for alg in algorithms}
    for r in range(n_runs):
        seed = base_seed + r
        for alg in algorithms:
            key = None
            if cache is not None:
                key = (alg, tuple(params[k] for k in _ALGO_PARAMS[alg]), seed)
            if key is not None and key in cache:
                record, history = cache[key]
            else:
                record, history = run_once(alg, values, weights, capacity, params, seed)
                if key is not None:
                    cache[key] = (record, history)
            records.append({"run": r, **record})
            histories[alg].append(history)
    return records, {alg: np.vstack(h) for alg, h in histories.items()}


def sanity_check(n_runs=N_RUNS, base_seed=BASE_SEED, params=None):
    """Kiểm thử cơ bản của mục 3.1: cả GA và WOA phải ra 220 trên ví dụ 5 vật.

    Theo Project_integrate.docx, với n nhỏ thế này mà không ra 220 thì code có
    lỗi. Chạy trước thực nghiệm chính để khỏi tốn 15 phút trên một bản code sai.

    Trả về:
        dict {algorithm: số lần chạy ra đúng 220 trên tổng n_runs}.
    """
    params = DEFAULT_PARAMS if params is None else params
    values, weights, capacity = validate_instance(*get_example_5())
    records, _ = run_config(values, weights, capacity, ALGORITHMS, params,
                            n_runs=n_runs, base_seed=base_seed)
    hits = {alg: 0 for alg in ALGORITHMS}
    for rec in records:
        if rec["best_value"] == EXAMPLE_5_OPTIMAL_VALUE:
            hits[rec["algorithm"]] += 1
    return hits


# ---------------------------------------------------------------------------
# Tổng hợp và kiểm định thống kê
# ---------------------------------------------------------------------------

def _add_gap(runs, instances):
    """Gắn mốc so sánh và gap vào từng lần chạy.

    gap = (ref - best_value) / ref * 100 (%), với ref là tối ưu DP nếu có, ngược
    lại là best-known. gap = 0 nghĩa là chạm mốc; gap luôn >= 0 khi ref là tối ưu.
    Best-known chỉ tính được **sau** khi mọi lần chạy xong, nên hàm này chạy ở
    cuối thay vì trong run_once.
    """
    best_seen = runs.groupby("instance")["best_value"].max()
    instances = instances.copy()
    ref, ref_type = [], []
    for _, row in instances.iterrows():
        if pd.notna(row["dp_value"]):
            ref.append(int(row["dp_value"]))
            ref_type.append("optimal")
        else:
            seen = int(best_seen.get(row["instance"], 0))
            ref.append(max(seen, int(row["greedy_value"])))
            ref_type.append("best_known")
    instances["ref_value"] = ref
    instances["ref_type"] = ref_type

    runs = runs.merge(instances[["instance", "ref_value", "ref_type"]], on="instance",
                      how="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        runs["gap"] = np.where(
            runs["ref_value"] > 0,
            (runs["ref_value"] - runs["best_value"]) / runs["ref_value"] * 100.0,
            0.0,
        )
    runs["hit_ref"] = runs["best_value"] >= runs["ref_value"]

    instances["greedy_gap"] = np.where(
        instances["ref_value"] > 0,
        (instances["ref_value"] - instances["greedy_value"]) / instances["ref_value"] * 100.0,
        0.0,
    )
    return runs, instances


def _two_sample_p(a, b):
    """p-value hai phía của kiểm định Mann–Whitney U (Wilcoxon rank-sum).

    Dùng để so sánh GA với WOA **trên một bộ dữ liệu**: 30 lần chạy GA và 30 lần
    chạy WOA là hai mẫu độc lập (hai thuật toán dùng bộ sinh ngẫu nhiên theo
    cách khác nhau, nên lần chạy thứ r của hai bên không ghép cặp được), không
    giả định phân phối chuẩn. Khi cả hai mẫu cùng là một hằng số (vd. cả 60 lần
    đều chạm tối ưu) thì scipy trả NaN; trường hợp đó hai thuật toán giống hệt
    nhau nên p = 1.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    if np.all(a == a[0]) and np.all(b == a[0]):
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def summarize(runs):
    """Bảng tổng hợp: mỗi dòng một (thực nghiệm, cấu hình, thuật toán).

    Các cột chính: best, mean, median, worst, std (của best_value qua các lần
    chạy), runtime_mean/std, gap_mean/best/worst, hit_rate (tỉ lệ lần chạy chạm
    mốc), iter_to_best_mean, và p_value so với thuật toán còn lại trên cùng cấu
    hình (NaN nếu cấu hình chỉ có một thuật toán, vd. dãy pm hoặc b).

    std dùng ddof=1 (độ lệch chuẩn mẫu), vì 30 lần chạy là một mẫu từ phân phối
    kết quả của thuật toán chứ không phải toàn bộ tổng thể.
    """
    keys = ["experiment", "instance", "config", "algorithm"]
    g = runs.groupby(keys, sort=False)
    summary = g.agg(
        n=("n", "first"),
        instance_type=("instance_type", "first"),
        capacity_ratio=("capacity_ratio", "first"),
        param=("param", "first"),
        param_value=("param_value", "first"),
        pop_size=("pop_size", "first"),
        max_iter=("max_iter", "first"),
        pc=("pc", "first"),
        pm=("pm", "first"),
        b=("b", "first"),
        runs=("run", "count"),
        ref_value=("ref_value", "first"),
        ref_type=("ref_type", "first"),
        best=("best_value", "max"),
        mean=("best_value", "mean"),
        median=("best_value", "median"),
        worst=("best_value", "min"),
        std=("best_value", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
        gap_best=("gap", "min"),
        gap_mean=("gap", "mean"),
        gap_worst=("gap", "max"),
        hit_rate=("hit_ref", "mean"),
        iter_to_best_mean=("iter_to_best", "mean"),
        runtime_mean=("runtime", "mean"),
        runtime_std=("runtime", lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0),
    ).reset_index()

    p_values = {}
    for (exp, inst, cfg), grp in runs.groupby(["experiment", "instance", "config"], sort=False):
        ga = grp.loc[grp["algorithm"] == "GA", "best_value"]
        woa = grp.loc[grp["algorithm"] == "WOA", "best_value"]
        p_values[(exp, inst, cfg)] = _two_sample_p(ga, woa) if len(ga) and len(woa) else np.nan
    summary["p_value"] = [
        p_values[(r.experiment, r.instance, r.config)] for r in summary.itertuples()
    ]
    return summary


def overall_tests(summary, alpha=0.05):
    """Kiểm định Wilcoxon signed-rank trên **nhiều bộ dữ liệu** của thực nghiệm chính.

    Mỗi bộ dữ liệu cho một cặp (gap trung bình của GA, gap trung bình của WOA) —
    hai giá trị trên cùng bộ dữ liệu nên đây là mẫu **ghép cặp**. Kiểm định này
    trả lời câu hỏi "xét chung mọi tình huống, một thuật toán có tốt hơn hẳn
    không", bổ sung cho p_value từng bộ trong summary.csv. Làm cho toàn bộ và cho
    từng nhóm (kiểu dữ liệu, sức chứa, nhóm kích thước).

    Bộ dữ liệu mà hai thuật toán có gap bằng nhau bị loại khỏi phép tính (cách
    xử lý mặc định "wilcox" của scipy), cột ``n_ties`` ghi lại số bộ bị loại.

    Trả về:
        pd.DataFrame, mỗi dòng một nhóm so sánh.
    """
    main = summary[(summary["experiment"] == "main")]
    pivot = main.pivot_table(index="instance", columns="algorithm", values="gap_mean")
    if not {"GA", "WOA"} <= set(pivot.columns):
        return pd.DataFrame()
    info = main.drop_duplicates("instance").set_index("instance")[
        ["n", "instance_type", "capacity_ratio"]
    ]
    pivot = pivot.join(info)

    size_of = {n: group for group, sizes in SIZE_GROUPS.items() for n in sizes}
    groups = [("all", "all", pivot)]
    for kieu, grp in pivot.groupby("instance_type", sort=False):
        groups.append(("instance_type", kieu, grp))
    for ratio, grp in pivot.groupby("capacity_ratio", sort=False):
        groups.append(("capacity_ratio", ratio, grp))
    pivot["size_group"] = pivot["n"].map(size_of).fillna("other")
    for sg, grp in pivot.groupby("size_group", sort=False):
        groups.append(("size_group", sg, grp))

    rows = []
    for by, level, grp in groups:
        ga = grp["GA"].to_numpy(dtype=float)
        woa = grp["WOA"].to_numpy(dtype=float)
        diff = ga - woa
        n_ties = int(np.sum(diff == 0))
        if np.all(diff == 0):
            p = 1.0
        elif len(diff) - n_ties < 1:
            p = np.nan
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = float(stats.wilcoxon(ga, woa, zero_method="wilcox").pvalue)
        better = "GA" if np.mean(ga) < np.mean(woa) else (
            "WOA" if np.mean(woa) < np.mean(ga) else "tie")
        rows.append({
            "by": by,
            "level": level,
            "n_instances": len(grp),
            "n_ties": n_ties,
            "GA_gap_mean": float(np.mean(ga)),
            "WOA_gap_mean": float(np.mean(woa)),
            "GA_wins": int(np.sum(ga < woa)),
            "WOA_wins": int(np.sum(woa < ga)),
            "lower_gap": better,
            "p_value": p,
            "significant": bool(p < alpha) if not np.isnan(p) else False,
        })
    return pd.DataFrame(rows)


def environment_info():
    """Thông tin môi trường chạy cho mục 3.1 (phiên bản Python, thư viện, máy)."""
    import matplotlib
    import scipy

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
    }


# ---------------------------------------------------------------------------
# Điều phối toàn bộ thực nghiệm
# ---------------------------------------------------------------------------

def _config_label(param, value):
    """Nhãn cấu hình, cũng dùng trong tên file nên tránh ký tự lạ (vd. '=')."""
    return "default" if param is None else f"{param}-{value}"


def _params_columns(algorithm, params):
    """Các cột tham số cho một dòng CSV; NaN ở tham số không áp dụng."""
    return {
        k: (params[k] if k in _ALGO_PARAMS[algorithm] else np.nan)
        for k in ("pop_size", "max_iter", "pc", "pm", "b")
    }


def run_experiment(out_dir="results", which=("main", "sensitivity"), n_runs=N_RUNS,
                   base_seed=BASE_SEED, instances=None, sens_plan=None,
                   save_data_dir=None, progress=None):
    """Chạy toàn bộ thực nghiệm và ghi kết quả ra out_dir.

    Tham số:
        out_dir: thư mục kết quả (tạo nếu chưa có).
        which: các nhóm cần chạy, tập con của ("main", "sensitivity").
        n_runs, base_seed: số lần chạy và seed gốc.
        instances: danh sách bộ dữ liệu cho thực nghiệm chính; None = main_instances().
        sens_plan: kế hoạch độ nhạy; None = sensitivity_plan().
        save_data_dir: nếu khác None, lưu mỗi bộ dữ liệu thành CSV (cột value,
            weight, dòng đầu ghi capacity) để tham chiếu trong báo cáo.
        progress: hàm progress(done, total, message) để báo tiến độ (GUI hoặc
            main() truyền vào); None thì im lặng.

    Trả về:
        dict các DataFrame: instances, runs, summary, overall.
    """
    out_dir = Path(out_dir)
    hist_dir = out_dir / "histories"
    hist_dir.mkdir(parents=True, exist_ok=True)

    which = tuple(which)
    instances = main_instances() if instances is None else instances
    sens_plan = sensitivity_plan() if sens_plan is None else sens_plan

    # Danh sách công việc: (experiment, spec, param, value, algorithms, params).
    jobs = []
    if "main" in which:
        for spec in instances:
            jobs.append(("main", spec, None, None, ALGORITHMS, DEFAULT_PARAMS))
    if "sensitivity" in which:
        for item in sens_plan:
            jobs.append(("sensitivity", item["spec"], item["param"], item["param_value"],
                         item["algorithms"], item["params"]))

    total_runs = sum(n_runs * len(job[4]) for job in jobs)
    done = 0

    instance_rows = {}
    data_cache = {}
    run_cache = {}
    all_records = []

    for exp, spec, param, value, algorithms, params in jobs:
        name = spec["instance"]
        if name not in data_cache:
            values, weights, capacity = load_instance(spec)
            data_cache[name] = (values, weights, capacity)
            ref = reference_values(values, weights, capacity)
            instance_rows[name] = {
                **spec,
                "capacity": capacity,
                "total_weight": int(weights.sum()),
                "total_value": int(values.sum()),
                **ref,
            }
            if save_data_dir is not None:
                _save_instance(Path(save_data_dir), name, values, weights, capacity)
        values, weights, capacity = data_cache[name]

        label = _config_label(param, value)
        if progress is not None:
            progress(done, total_runs, f"[{exp}] {name} | {label}")

        cache = run_cache.setdefault(name, {})
        records, histories = run_config(values, weights, capacity, algorithms, params,
                                        n_runs=n_runs, base_seed=base_seed, cache=cache)
        for rec in records:
            all_records.append({
                "experiment": exp,
                **spec,
                "capacity": capacity,
                "config": label,
                "param": param if param is not None else "default",
                "param_value": value,
                **_params_columns(rec["algorithm"], params),
                **rec,
            })
        np.savez_compressed(hist_dir / f"{exp}__{name}__{label}.npz", **histories)
        done += n_runs * len(algorithms)

    if progress is not None:
        progress(done, total_runs, "Đang tổng hợp kết quả")

    runs = pd.DataFrame(all_records)
    inst_df = pd.DataFrame(list(instance_rows.values()))
    runs, inst_df = _add_gap(runs, inst_df)

    # Thứ tự cột dễ đọc: định danh -> tham số -> kết quả.
    front = ["experiment", "instance", "n", "instance_type", "capacity_ratio", "data_range",
             "data_seed", "capacity", "config", "param", "param_value", "algorithm", "run",
             "seed", "pop_size", "max_iter", "pc", "pm", "b", "best_value", "ref_value",
             "ref_type", "gap", "hit_ref", "total_weight", "n_selected", "iter_to_best",
             "runtime"]
    runs = runs[front + [c for c in runs.columns if c not in front]]

    summary = summarize(runs)
    overall = overall_tests(summary)

    inst_df.to_csv(out_dir / "instances.csv", index=False, encoding="utf-8")
    runs.to_csv(out_dir / "runs.csv", index=False, encoding="utf-8")
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")
    if not overall.empty:
        overall.to_csv(out_dir / "overall_tests.csv", index=False, encoding="utf-8")

    meta = environment_info()
    meta.update({
        "n_runs": n_runs,
        "base_seed": base_seed,
        "data_seed": DATA_SEED,
        "default_params": DEFAULT_PARAMS,
        "experiments": list(which),
        "n_instances_main": len(instances) if "main" in which else 0,
    })
    with open(out_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {"instances": inst_df, "runs": runs, "summary": summary, "overall": overall}


def _save_instance(data_dir, name, values, weights, capacity):
    """Lưu một bộ dữ liệu ra CSV: dòng chú thích đầu ghi capacity, sau đó value,weight."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(f"# capacity={capacity}\n")
        pd.DataFrame({"value": values, "weight": weights}).to_csv(f, index=False)


# ---------------------------------------------------------------------------
# Đọc lại kết quả và vẽ hình (dùng visualize.py của Phát)
# ---------------------------------------------------------------------------

def load_histories(out_dir, experiment, instance, config="default"):
    """Đọc đường hội tụ đã lưu: dict {algorithm: np.ndarray (n_runs, max_iter)}.

    Ví dụ dùng với visualize.py:
        h = load_histories("results", "main", "uncorrelated_n100_R1000_c25_s2026")
        plot_convergence(h["GA"], h["WOA"], optimal_value=..., show_std=True)
    """
    path = Path(out_dir) / "histories" / f"{experiment}__{instance}__{config}.npz"
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def make_figures(out_dir="results", experiment="main", progress=None):
    """Vẽ hình hội tụ, boxplot và thời gian cho từng bộ dữ liệu của một thực nghiệm.

    Đọc lại từ runs.csv và histories/ nên chạy được độc lập sau khi thực nghiệm
    xong (python experiment.py --plots-only), không phải chạy lại 30 lần.
    Hình lưu ở out_dir/figures/<instance>/{convergence,boxplot,runtime}.png.

    Trả về:
        Số bộ dữ liệu đã vẽ.
    """
    # Import trễ: chỉ cần matplotlib khi vẽ, chạy thực nghiệm không phụ thuộc nó.
    from visualize import plot_boxplot, plot_convergence, plot_runtime

    out_dir = Path(out_dir)
    runs = pd.read_csv(out_dir / "runs.csv")
    runs = runs[(runs["experiment"] == experiment) & (runs["config"] == "default")]
    names = list(dict.fromkeys(runs["instance"]))

    for i, name in enumerate(names):
        if progress is not None:
            progress(i, len(names), f"Vẽ hình {name}")
        grp = runs[runs["instance"] == name]
        ga = grp[grp["algorithm"] == "GA"]
        woa = grp[grp["algorithm"] == "WOA"]
        if ga.empty or woa.empty:
            continue
        ref = grp["ref_value"].iloc[0]
        opt = int(ref) if grp["ref_type"].iloc[0] == "optimal" else None
        fig_dir = out_dir / "figures" / name
        h = load_histories(out_dir, experiment, name)

        plot_convergence(h["GA"], h["WOA"], optimal_value=opt, show_std=True,
                         title=f"Đường hội tụ trung bình — {name}",
                         save_path=fig_dir / "convergence.png")
        plot_boxplot(ga["best_value"].to_numpy(), woa["best_value"].to_numpy(),
                     optimal_value=opt, title=f"Chất lượng nghiệm — {name}",
                     save_path=fig_dir / "boxplot.png")
        plot_runtime(ga["runtime"].to_numpy(), woa["runtime"].to_numpy(),
                     title=f"Thời gian chạy — {name}",
                     save_path=fig_dir / "runtime.png")
    return len(names)


# ---------------------------------------------------------------------------
# Giao diện dòng lệnh
# ---------------------------------------------------------------------------

def _print_progress(done, total, message):
    pct = 100.0 * done / total if total else 100.0
    print(f"  [{pct:5.1f}%] {message}", flush=True)


def _print_overview(result):
    """In bảng tóm tắt ngắn của thực nghiệm chính ra màn hình."""
    summary = result["summary"]
    main = summary[summary["experiment"] == "main"]
    if not main.empty:
        view = main.pivot_table(index=["n", "instance_type", "capacity_ratio"],
                                columns="algorithm", values="gap_mean")
        print("\nGap trung bình (%) so với mốc, thực nghiệm chính:")
        with pd.option_context("display.float_format", "{:.3f}".format,
                               "display.width", 120):
            print(view)
    overall = result["overall"]
    if overall is not None and not overall.empty:
        print("\nWilcoxon signed-rank trên các bộ dữ liệu (gap trung bình):")
        cols = ["by", "level", "n_instances", "GA_gap_mean", "WOA_gap_mean",
                "GA_wins", "WOA_wins", "p_value"]
        with pd.option_context("display.float_format", "{:.4f}".format,
                               "display.width", 120):
            print(overall[cols].to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Thực nghiệm GA và WOA cho Knapsack 0/1 (mục 3.1 của báo cáo).")
    parser.add_argument("--out", default="results", help="thư mục kết quả (mặc định results)")
    parser.add_argument("--runs", type=int, default=N_RUNS,
                        help=f"số lần chạy mỗi cấu hình (mặc định {N_RUNS})")
    parser.add_argument("--only", choices=("main", "sensitivity"),
                        help="chỉ chạy một nhóm thực nghiệm")
    parser.add_argument("--quick", action="store_true",
                        help="chạy thử nhanh: ít bộ dữ liệu, 5 lần/cấu hình, ghi vào results_quick")
    parser.add_argument("--no-plots", action="store_true", help="không vẽ hình")
    parser.add_argument("--plots-only", action="store_true",
                        help="chỉ vẽ lại hình từ kết quả đã có trong --out")
    parser.add_argument("--save-data", action="store_true",
                        help="lưu các bộ dữ liệu sinh ra vào thư mục data/")
    args = parser.parse_args(argv)

    if args.plots_only:
        count = make_figures(args.out, progress=_print_progress)
        print(f"Đã vẽ hình cho {count} bộ dữ liệu vào {Path(args.out) / 'figures'}")
        return 0

    which = (args.only,) if args.only else ("main", "sensitivity")
    instances = None
    sens = None
    n_runs = args.runs
    out = args.out
    if args.quick:
        instances = main_instances(sizes=(10, 50), types=("uncorrelated", "strongly_correlated"))
        sens = sensitivity_plan(grid={"pm": ((0.005, 0.01), ("GA",)),
                                      "b": ((0.5, 1.0), ("WOA",))},
                                n=50, types=("uncorrelated",))
        n_runs = min(n_runs, 5)
        out = "results_quick" if args.out == "results" else args.out

    print("Bước 1/3: kiểm thử cơ bản trên ví dụ 5 vật (phải ra 220)...")
    hits = sanity_check(n_runs=n_runs)
    for alg, k in hits.items():
        print(f"  {alg}: {k}/{n_runs} lần ra 220")
    if any(k < n_runs for k in hits.values()):
        print("  Cảnh báo: có lần chạy không ra 220 — kiểm tra lại GA/WOA trước khi dùng số liệu.")

    print(f"Bước 2/3: chạy thực nghiệm {', '.join(which)} ({n_runs} lần/cấu hình)...")
    t0 = time.perf_counter()
    result = run_experiment(out, which=which, n_runs=n_runs, instances=instances,
                            sens_plan=sens, save_data_dir="data" if args.save_data else None,
                            progress=_print_progress)
    print(f"  Xong sau {time.perf_counter() - t0:.1f} giây. Kết quả ở thư mục {out}/")
    _print_overview(result)

    if not args.no_plots and "main" in which:
        print("\nBước 3/3: vẽ hình bằng visualize.py...")
        count = make_figures(out)
        print(f"  Đã vẽ hình cho {count} bộ dữ liệu vào {Path(out) / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())