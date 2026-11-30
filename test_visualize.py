"""
Kiểm thử module visualize.py bằng kết quả
chạy thực tế của GA và WOA.

Phụ trách: Phát.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from matplotlib.figure import Figure

from ga import run_ga
from woa import run_woa

from visualize import (
    plot_convergence,
    plot_boxplot,
    plot_runtime,
    plot_from_csv,
)


def main():

    # 1. Thiet lap du lieu kiem thu
    rng = np.random.default_rng(42)

    n = 50

    values = rng.integers(10, 100, size=n)
    weights = rng.integers(10, 100, size=n)

    capacity = int(weights.sum() * 0.25)

    pop_size = 30
    max_iter = 50
    num_runs = 10

    output_dir = Path("results/test_visualize")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    ga_histories = []
    woa_histories = []

    ga_values = []
    woa_values = []

    ga_times = []
    woa_times = []

    records = []

    # 2. Chay GA va WOA
    print("=== CHAY THU GA VA WOA ===")

    for seed in range(num_runs):

        start = perf_counter()

        ga_x, ga_value, ga_history = run_ga(
            values,
            weights,
            capacity,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
        )

        ga_time = perf_counter() - start

        start = perf_counter()

        woa_x, woa_value, woa_history = run_woa(
            values,
            weights,
            capacity,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
        )

        woa_time = perf_counter() - start

        assert np.dot(ga_x, weights) <= capacity
        assert np.dot(woa_x, weights) <= capacity

        ga_histories.append(ga_history)
        woa_histories.append(woa_history)

        ga_values.append(ga_value)
        woa_values.append(woa_value)

        ga_times.append(ga_time)
        woa_times.append(woa_time)

        records.append({
            "algorithm": "GA",
            "seed": seed,
            "best_value": ga_value,
            "runtime": ga_time,
        })

        records.append({
            "algorithm": "WOA",
            "seed": seed,
            "best_value": woa_value,
            "runtime": woa_time,
        })

        print(
            f"Seed {seed:02d} | "
            f"GA: {ga_value} | "
            f"WOA: {woa_value}"
        )

    print("[PASS] Chay GA va WOA thanh cong")

    # 3. Kiem thu duong hoi tu
    print("\n=== TEST 1: CONVERGENCE ===")

    fig = plot_convergence(
        ga_histories,
        woa_histories,
        save_path=output_dir / "convergence.png",
        show_std=True,
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 2

    assert np.allclose(
        fig.axes[0].lines[0].get_ydata(),
        np.mean(ga_histories, axis=0)
    )

    assert np.allclose(
        fig.axes[0].lines[1].get_ydata(),
        np.mean(woa_histories, axis=0)
    )

    assert (
        output_dir / "convergence.png"
    ).is_file()

    print("[PASS] Duong hoi tu")

    # 4. Kiem thu boxplot
    print("\n=== TEST 2: BOXPLOT ===")

    fig = plot_boxplot(
        ga_values,
        woa_values,
        save_path=output_dir / "boxplot.png",
    )

    assert isinstance(fig, Figure)

    assert (
        output_dir / "boxplot.png"
    ).is_file()

    print("[PASS] Boxplot")

    # 5. Kiem thu bieu do thoi gian
    print("\n=== TEST 3: RUNTIME ===")

    fig = plot_runtime(
        ga_times,
        woa_times,
        save_path=output_dir / "runtime.png",
    )

    assert isinstance(fig, Figure)

    bar_heights = [
        bar.get_height()
        for bar in fig.axes[0].patches
    ]

    assert np.allclose(
        bar_heights,
        [np.mean(ga_times), np.mean(woa_times)]
    )

    assert (
        output_dir / "runtime.png"
    ).is_file()

    print("[PASS] Bieu do thoi gian")

    # 6. Xuat CSV
    print("\n=== TEST 4: DOC FILE CSV ===")

    df = pd.DataFrame(records)

    csv_path = output_dir / "test_results.csv"

    df.to_csv(csv_path, index=False)

    figures = plot_from_csv(
        csv_path,
        output_dir=output_dir / "from_csv",
    )

    assert set(figures) == {
        "boxplot",
        "runtime"
    }

    assert all(
        isinstance(f, Figure)
        for f in figures.values()
    )

    assert (
        output_dir / "from_csv" / "boxplot.png"
    ).is_file()

    assert (
        output_dir / "from_csv" / "runtime.png"
    ).is_file()

    print("[PASS] Doc CSV va xuat bieu do")

    # 7. Kiem thu kha nang nhung GUI
    print("\n=== TEST 5: TICH HOP GUI ===")

    gui_fig = Figure(figsize=(6, 4))
    gui_ax = gui_fig.add_subplot(111)

    returned_fig = plot_convergence(
        ga_histories[0],
        woa_histories[0],
        ax=gui_ax,
    )

    assert returned_fig is gui_fig
    assert len(gui_fig.axes) == 1

    # Kiem tra ve lai tren cung Axes
    plot_convergence(
        ga_histories[1],
        woa_histories[1],
        ax=gui_ax,
    )

    assert len(gui_ax.lines) == 2

    print("[PASS] Su dung lai Figure va Axes")

    # 8. Kiem tra du lieu khong hop le
    print("\n=== TEST 6: DU LIEU SAI ===")

    invalid_cases = [
        lambda: plot_convergence([], [1, 2]),
        lambda: plot_convergence([2, 1], [1, 2]),
        lambda: plot_convergence([1], [1, 2]),
        lambda: plot_boxplot([], [1, 2]),
        lambda: plot_runtime([-1], [1]),
        lambda: plot_runtime([np.nan], [1]),
    ]

    for case in invalid_cases:

        try:
            case()

        except ValueError:
            pass

        else:
            raise AssertionError(
                "Khong phat hien du lieu sai"
            )

    print("[PASS] Phat hien du lieu khong hop le")

    # 9. Tong hop ket qua
    print("\n=== KET QUA CHAY THU ===")

    for label, scores, times in [
        ("GA", ga_values, ga_times),
        ("WOA", woa_values, woa_times),
    ]:

        print(
            f"{label}: "
            f"Best={max(scores)}, "
            f"Mean={np.mean(scores):.2f}, "
            f"Worst={min(scores)}, "
            f"Std={np.std(scores):.2f}, "
            f"Time={np.mean(times):.4f}s"
        )

    print("\n" + "=" * 45)
    print("ALL TESTS PASSED - VISUALIZE")
    print("=" * 45)

    print(
        "Thu muc ket qua:",
        output_dir.resolve()
    )


if __name__ == "__main__":
    main()
