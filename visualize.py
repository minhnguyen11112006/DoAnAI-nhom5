"""
Module trực quan hóa kết quả thực nghiệm
của GA và WOA cho bài toán Knapsack 0/1.

Phụ trách: Phát.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib.figure import Figure


__all__ = [
    "plot_convergence",
    "plot_boxplot",
    "plot_runtime",
    "plot_from_csv",
]


GA_COLOR = "#2563EB"
WOA_COLOR = "#EA580C"


def _create_axes(figsize=(8, 5), ax=None):
    """Tạo Figure mới hoặc sử dụng Axes có sẵn."""

    if ax is None:
        fig = Figure(
            figsize=figsize,
            layout="constrained"
        )
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure
        ax.clear()

    return fig, ax


def _save_figure(fig, save_path):
    """Lưu biểu đồ nếu có đường dẫn đầu ra."""

    if save_path is not None:
        path = Path(save_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )


def _validate_data(data, name):
    """Kiểm tra dữ liệu số không rỗng và hữu hạn."""

    data = np.asarray(data, dtype=float)

    if data.size == 0:
        raise ValueError(
            f"{name} không được rỗng."
        )

    if not np.all(np.isfinite(data)):
        raise ValueError(
            f"{name} chứa giá trị không hợp lệ."
        )

    return data


def _validate_history(history, name):
    """Chuẩn hóa history về dạng (số lần chạy, số vòng lặp)."""

    history = _validate_data(history, name)

    if history.ndim == 1:
        history = history.reshape(1, -1)

    if history.ndim != 2:
        raise ValueError(
            f"{name} phải là mảng một hoặc hai chiều."
        )

    if np.any(np.diff(history, axis=1) < 0):
        raise ValueError(
            f"{name} phải là lịch sử không giảm."
        )

    return history


def plot_convergence(
    ga_history,
    woa_history,
    optimal_value=None,
    title="So sánh đường hội tụ GA và WOA",
    save_path=None,
    ax=None,
    show_std=False,
):
    """
    Vẽ đường hội tụ của GA và WOA.

    History có thể là:
        - Một danh sách giá trị qua các vòng lặp.
        - Một ma trận history của nhiều lần chạy.

    Trả về:
        matplotlib.figure.Figure
    """

    ga = _validate_history(
        ga_history, "GA history"
    )

    woa = _validate_history(
        woa_history, "WOA history"
    )

    if ga.shape[1] != woa.shape[1]:
        raise ValueError(
            "GA và WOA phải có cùng số vòng lặp."
        )

    fig, ax = _create_axes(ax=ax)

    iterations = np.arange(1, ga.shape[1] + 1)

    for data, label, color in [
        (ga, "GA", GA_COLOR),
        (woa, "WOA", WOA_COLOR),
    ]:
        mean = np.mean(data, axis=0)

        ax.plot(
            iterations,
            mean,
            label=label,
            color=color,
            linewidth=2
        )

        if show_std and data.shape[0] > 1:

            std = np.std(data, axis=0)

            ax.fill_between(
                iterations,
                mean - std,
                mean + std,
                color=color,
                alpha=0.15
            )

    if optimal_value is not None:

        ax.axhline(
            optimal_value,
            color="#64748B",
            linestyle="--",
            linewidth=1.5,
            label="Tối ưu (DP)"
        )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Giá trị tốt nhất")
    ax.grid(alpha=0.25)
    ax.legend()

    _save_figure(fig, save_path)

    return fig


def plot_boxplot(
    ga_values,
    woa_values,
    optimal_value=None,
    title="So sánh chất lượng nghiệm GA và WOA",
    save_path=None,
    ax=None,
):
    """
    Vẽ boxplot giá trị nghiệm tốt nhất
    qua nhiều lần chạy độc lập.
    """

    ga = _validate_data(
        ga_values, "GA values"
    )

    woa = _validate_data(
        woa_values, "WOA values"
    )

    if ga.ndim != 1 or woa.ndim != 1:
        raise ValueError(
            "Dữ liệu boxplot phải là mảng một chiều."
        )

    fig, ax = _create_axes(ax=ax)

    boxes = ax.boxplot(
        [ga, woa],
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        medianprops={
            "color": "#111827",
            "linewidth": 1.5,
        },
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#111827",
        }
    )

    for patch, color in zip(
        boxes["boxes"],
        [GA_COLOR, WOA_COLOR]
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["GA", "WOA"])

    if optimal_value is not None:

        ax.axhline(
            optimal_value,
            color="#64748B",
            linestyle="--",
            label="Tối ưu (DP)"
        )

        ax.legend()

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Thuật toán")
    ax.set_ylabel("Giá trị nghiệm tốt nhất")
    ax.grid(axis="y", alpha=0.25)

    _save_figure(fig, save_path)

    return fig


def plot_runtime(
    ga_times,
    woa_times,
    title="So sánh thời gian chạy GA và WOA",
    save_path=None,
    ax=None,
):
    """
    Vẽ biểu đồ cột thời gian chạy trung bình.

    Đơn vị đầu vào: giây.
    Thanh sai số biểu diễn độ lệch chuẩn.
    """

    ga = _validate_data(
        ga_times, "GA times"
    )

    woa = _validate_data(
        woa_times, "WOA times"
    )

    if ga.ndim != 1 or woa.ndim != 1:
        raise ValueError(
            "Dữ liệu thời gian phải là mảng một chiều."
        )

    if np.any(ga < 0) or np.any(woa < 0):
        raise ValueError(
            "Thời gian chạy không được âm."
        )

    means = [
        float(np.mean(ga)),
        float(np.mean(woa))
    ]

    stds = [
        float(np.std(ga)),
        float(np.std(woa))
    ]

    fig, ax = _create_axes(ax=ax)

    bars = ax.bar(
        ["GA", "WOA"],
        means,
        yerr=stds,
        capsize=5,
        color=[GA_COLOR, WOA_COLOR],
        width=0.5,
        alpha=0.85
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.4f} s" for v in means],
        padding=5
    )

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Thuật toán")
    ax.set_ylabel("Thời gian trung bình (giây)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.set_ylim(
        0,
        max(
            max(m + s for m, s in zip(means, stds))
            * 1.2,
            0.001
        )
    )

    _save_figure(fig, save_path)

    return fig


def plot_from_csv(
    csv_path,
    output_dir=None,
    algorithm_col="algorithm",
    value_col="best_value",
    time_col="runtime",
):
    """
    Đọc CSV của một cấu hình thực nghiệm.

    Mỗi dòng tương ứng một lần chạy.

    Các cột mặc định:
        algorithm: GA hoặc WOA
        best_value: giá trị nghiệm tốt nhất
        runtime: thời gian chạy (giây)

    Trả về dictionary chứa các Figure.
    """

    df = pd.read_csv(csv_path)

    required = {
        algorithm_col,
        value_col,
        time_col
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"CSV thiếu các cột: {sorted(missing)}"
        )

    algorithms = (
        df[algorithm_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    ga = df.loc[algorithms == "GA"]
    woa = df.loc[algorithms == "WOA"]

    if ga.empty or woa.empty:
        raise ValueError(
            "CSV phải có dữ liệu của cả GA và WOA."
        )

    boxplot_path = None
    runtime_path = None

    if output_dir is not None:
        output_dir = Path(output_dir)

        boxplot_path = output_dir / "boxplot.png"
        runtime_path = output_dir / "runtime.png"

    figures = {
        "boxplot": plot_boxplot(
            ga[value_col].to_numpy(),
            woa[value_col].to_numpy(),
            save_path=boxplot_path
        ),

        "runtime": plot_runtime(
            ga[time_col].to_numpy(),
            woa[time_col].to_numpy(),
            save_path=runtime_path
        ),
    }

    return figures
