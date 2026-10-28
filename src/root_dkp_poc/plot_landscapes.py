"""Clean 3x5 landscape figures for ROOT-DKP PoC."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties

from .dynamics import ChangeTarget, default_amplitude, generate_environment_sequence, sigma_levels
from .instance import BaseInstance
from .knapsack import bitstring_label, fitness_landscape


def average_fitness_h2(values_t: np.ndarray, values_tp1: np.ndarray) -> np.ndarray:
    """Average fitness with horizon H=2: (f(x,t) + f(x,t+1)) / 2."""
    return 0.5 * (values_t + values_tp1)

FIGURE_TITLES: dict[ChangeTarget, str] = {
    "C": "Capacity dynamics",
    "p": "Profit dynamics",
    "w": "Weight dynamics",
}

ROW_TARGETS: list[ChangeTarget] = ["C", "w", "p"]
ROW_LABELS: dict[ChangeTarget, str] = {
    "C": "Capacity (C)",
    "w": "Weights (w)",
    "p": "Profits (p)",
}

SIGMA_SERIES_STYLE = [
    {"color": "#2c7fb8", "marker": "o", "linestyle": "-"},
    {"color": "#7fcdbb", "marker": "s", "linestyle": "--"},
    {"color": "#d95f0e", "marker": "^", "linestyle": "-."},
]


def _helvetica_font(weight: str = "normal", size: float | None = None) -> FontProperties:
    """Resolve Helvetica (or closest available) for all chart text."""
    # Prefer faces that expose a reliable bold weight on macOS.
    if weight in {"bold", "heavy"}:
        preferred = ["Helvetica Bold", "Helvetica-Bold", "Arial Bold", "Arial", "Helvetica", "DejaVu Sans"]
    else:
        preferred = ["Helvetica", "Arial", "DejaVu Sans"]
    chosen = preferred[-1]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            chosen = name
            break
    # Avoid requesting unavailable bold weights on plain Helvetica.
    use_weight = "normal" if "Bold" in chosen or weight == "normal" else weight
    if chosen in {"Helvetica", "Arial"} and weight in {"bold", "heavy"}:
        use_weight = "bold"
    kwargs: dict = {"family": chosen, "weight": use_weight}
    if size is not None:
        kwargs["size"] = size
    try:
        return FontProperties(**kwargs)
    except Exception:
        return FontProperties(family="DejaVu Sans", weight="normal", size=size)


def _configure_style() -> None:
    sns.set_theme(style="white", context="paper")
    helv = _helvetica_font()
    family = helv.get_name()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [family, "Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": family,
            "mathtext.bf": family,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "0.2",
            "axes.labelcolor": "0.1",
            "text.color": "0.1",
            "xtick.color": "0.2",
            "ytick.color": "0.2",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_landscape_grid(
    base: BaseInstance,
    target: ChangeTarget,
    n_envs: int,
    period: float,
    seed: int,
    out_dir: Path,
) -> tuple[Path, Path]:
    """
    Build a 3 (sigma) x 5 (environments) figure of fitness landscapes.

    Solutions on the x-axis are ordered as binary integers
    ``00000, 00001, ..., 11111``. The current-environment optimum is red;
    the robust optimum for H=2 (average of f at t and t+1) is black. When
    both coincide, the bar is red with a black edge.

    Returns paths to the saved PDF and PNG.
    """
    _configure_style()
    font_reg = _helvetica_font(size=8)
    font_title = _helvetica_font(weight="bold", size=11)
    font_sup = _helvetica_font(weight="bold", size=14)
    font_ylab = _helvetica_font(size=9)
    font_tick = _helvetica_font(size=5.5)
    font_opt = _helvetica_font(weight="bold", size=5.5)
    font_note = _helvetica_font(size=9)

    amplitude = default_amplitude(target, base)
    levels = sigma_levels(amplitude)
    n_rows = len(levels)
    n_cols = n_envs

    # Square panels; extra bottom margin for rotated binary tick labels
    panel = 2.35
    fig_w = panel * n_cols + 1.6
    fig_h = panel * n_rows + 2.0
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        gridspec_kw={"wspace": 0.32, "hspace": 0.55},
    )
    fig.patch.set_facecolor("white")

    muted = sns.color_palette("Blues", n_colors=6)[2]
    opt_color = "#d62728"  # current-environment optimum
    robust_color = "#111111"  # H=2 robust optimum at t
    prev_robust_color = "#888888"  # solution whose f(t) enters R at t-1

    # Shared phases / capacity phase across sigma rows for fair comparison
    phase_rng = np.random.default_rng(seed + 17)
    n = base.profits.shape[0]
    phases = phase_rng.uniform(0.0, 2.0 * np.pi, size=n)
    capacity_phase = float(phase_rng.uniform(0.0, 2.0 * np.pi))

    for r, (sigma_label, sigma) in enumerate(levels):
        rng = np.random.default_rng(seed + 1000 * (r + 1))
        envs = generate_environment_sequence(
            base=base,
            target=target,
            n_envs=n_envs,
            sigma=sigma,
            amplitude=amplitude,
            period=period,
            rng=rng,
            phases=phases,
            capacity_phase=capacity_phase,
        )

        row_values: list[np.ndarray] = []
        row_meta: list[tuple[np.ndarray, int]] = []
        for env in envs:
            sols, vals, opt_i = fitness_landscape(env)
            row_values.append(vals)
            row_meta.append((sols, opt_i))

        # Robust index for H=2 at each t with a successor environment
        robust_indices: list[int | None] = [None] * n_envs
        for t in range(n_envs - 1):
            aff = average_fitness_h2(row_values[t], row_values[t + 1])
            robust_indices[t] = int(np.argmax(aff))

        y_max = max(float(np.max(v)) for v in row_values)
        y_max = y_max * 1.08 if y_max > 0 else 1.0

        for c, (vals, (sols, opt_i)) in enumerate(zip(row_values, row_meta)):
            ax = axes[r, c]
            ax.set_facecolor("white")
            n_sol = len(vals)
            x = np.arange(n_sol)
            rob_i = robust_indices[c]
            # Solution whose f(., t) entered R(., t-1) with H=2
            prev_rob_i = robust_indices[c - 1] if c > 0 else None

            face_colors: list[str] = []
            edge_colors: list[str] = []
            line_widths: list[float] = []
            for i in range(n_sol):
                is_env_opt = i == opt_i
                is_rob_opt = rob_i is not None and i == rob_i
                is_prev = prev_rob_i is not None and i == prev_rob_i

                if is_env_opt and is_rob_opt:
                    face_colors.append(opt_color)
                    edge_colors.append(robust_color)
                    line_widths.append(1.4)
                elif is_env_opt and is_prev:
                    face_colors.append(opt_color)
                    edge_colors.append(prev_robust_color)
                    line_widths.append(1.4)
                elif is_rob_opt and is_prev:
                    face_colors.append(robust_color)
                    edge_colors.append(prev_robust_color)
                    line_widths.append(1.4)
                elif is_env_opt:
                    face_colors.append(opt_color)
                    edge_colors.append(opt_color)
                    line_widths.append(0.0)
                elif is_rob_opt:
                    face_colors.append(robust_color)
                    edge_colors.append(robust_color)
                    line_widths.append(0.0)
                elif is_prev:
                    face_colors.append(prev_robust_color)
                    edge_colors.append(prev_robust_color)
                    line_widths.append(0.0)
                else:
                    face_colors.append(muted)
                    edge_colors.append(muted)
                    line_widths.append(0.0)

            ax.bar(
                x,
                vals,
                color=face_colors,
                edgecolor=edge_colors,
                linewidth=line_widths,
                width=0.85,
                zorder=2,
            )
            ax.set_ylim(0.0, y_max)
            ax.set_xlim(-0.5, n_sol - 0.5)
            ax.set_box_aspect(1)

            if r == 0:
                title = rf"$t={c}$"
                if c == n_envs - 1:
                    title += r" (no $H{=}2$)"
                ax.set_title(title, fontproperties=font_title, pad=6)

            if c == 0:
                ax.set_ylabel(
                    sigma_label + "\n" + r"$f(\mathbf{x},t)$",
                    fontproperties=font_ylab,
                )
            else:
                ax.set_ylabel("")

            ax.set_xlabel("")
            # Binary order on x; show every 5th label (+ marked optima) to avoid overlap
            step = 5
            tick_pos = list(range(0, n_sol, step))
            if (n_sol - 1) not in tick_pos:
                tick_pos.append(n_sol - 1)
            for special in (opt_i, rob_i, prev_rob_i):
                if special is not None and special not in tick_pos:
                    tick_pos.append(special)
            tick_pos = sorted(tick_pos)
            tick_labels = [bitstring_label(sols[i]) for i in tick_pos]
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(tick_labels, rotation=90, ha="center", va="top")
            for tick_label, tick_idx in zip(ax.get_xticklabels(), tick_pos):
                if tick_idx == opt_i:
                    tick_label.set_fontproperties(font_opt)
                    tick_label.set_color(opt_color)
                elif rob_i is not None and tick_idx == rob_i:
                    tick_label.set_fontproperties(font_opt)
                    tick_label.set_color(robust_color)
                elif prev_rob_i is not None and tick_idx == prev_rob_i:
                    tick_label.set_fontproperties(font_opt)
                    tick_label.set_color(prev_robust_color)
                else:
                    tick_label.set_fontproperties(font_tick)
                    tick_label.set_color("0.25")

            for ylab in ax.get_yticklabels():
                ylab.set_fontproperties(font_reg)
            ax.tick_params(axis="y", labelsize=7)
            ax.tick_params(axis="x", length=2, pad=1)
            sns.despine(ax=ax)

    fig.suptitle(
        FIGURE_TITLES[target],
        fontproperties=font_sup,
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        r"Red = env.\ opt.; black = robust opt.\ at $t$ ($H{=}2$); "
        r"gray = $f(\cdot,t)$ used in $R$ at $t{-}1$; "
        r"colored edge = coincidence. Last $t$: no robust mark.",
        ha="center",
        fontproperties=font_note,
        color="0.35",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = {"C": "landscape_C", "p": "landscape_p", "w": "landscape_w"}[target]
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return pdf_path, png_path


def _optimum_series(
    base: BaseInstance,
    target: ChangeTarget,
    n_envs: int,
    sigma: float,
    amplitude: float,
    period: float,
    seed: int,
    row_index: int,
    phases: np.ndarray,
    capacity_phase: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (f(x*, t), Hamming(x*_t, x*_{t-1})) for t = 0..n_envs-1."""
    rng = np.random.default_rng(seed + 1000 * (row_index + 1))
    envs = generate_environment_sequence(
        base=base,
        target=target,
        n_envs=n_envs,
        sigma=sigma,
        amplitude=amplitude,
        period=period,
        rng=rng,
        phases=phases,
        capacity_phase=capacity_phase,
    )
    opt_fitness = np.empty(n_envs, dtype=float)
    opt_bits = np.empty((n_envs, base.profits.shape[0]), dtype=np.int8)
    for t, env in enumerate(envs):
        sols, vals, opt_i = fitness_landscape(env)
        opt_fitness[t] = float(vals[opt_i])
        opt_bits[t] = sols[opt_i]

    hamming = np.full(n_envs, np.nan, dtype=float)
    for t in range(1, n_envs):
        hamming[t] = float(np.sum(opt_bits[t] != opt_bits[t - 1]))
    return opt_fitness, hamming


def plot_optimum_metrics(
    base: BaseInstance,
    n_envs: int,
    period: float,
    seed: int,
    out_dir: Path,
) -> tuple[Path, Path]:
    """
    3x2 figure: rows = change target (C, w, p); columns = f(x*,t) and
    Hamming distance between consecutive optima. Series = sigma levels.
    """
    _configure_style()
    font_reg = _helvetica_font(size=9)
    font_title = _helvetica_font(weight="bold", size=11)
    font_sup = _helvetica_font(weight="bold", size=14)
    font_row = _helvetica_font(weight="bold", size=10)
    font_ylab = _helvetica_font(size=10)
    font_leg = _helvetica_font(size=8)
    font_note = _helvetica_font(size=9)

    n_rows = len(ROW_TARGETS)
    n_cols = 2
    # Wider figure to accommodate longer time series
    panel_w = max(4.2, 0.22 * n_envs)
    panel_h = 2.5
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(panel_w * n_cols + 1.8, panel_h * n_rows + 1.3),
        squeeze=False,
        gridspec_kw={"wspace": 0.22, "hspace": 0.35},
    )
    fig.patch.set_facecolor("white")

    phase_rng = np.random.default_rng(seed + 17)
    n = base.profits.shape[0]
    phases = phase_rng.uniform(0.0, 2.0 * np.pi, size=n)
    capacity_phase = float(phase_rng.uniform(0.0, 2.0 * np.pi))

    t_axis = np.arange(n_envs)
    legend_handles = None
    legend_labels = None

    # Sparse x ticks for long horizons
    if n_envs <= 10:
        xticks = list(t_axis)
    else:
        step = max(5, n_envs // 6)
        xticks = list(range(0, n_envs, step))
        if (n_envs - 1) not in xticks:
            xticks.append(n_envs - 1)

    for r, target in enumerate(ROW_TARGETS):
        amplitude = default_amplitude(target, base)
        levels = sigma_levels(amplitude)

        ax_f = axes[r, 0]
        ax_h = axes[r, 1]
        for ax in (ax_f, ax_h):
            ax.set_facecolor("white")
            ax.set_xticks(xticks)
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(font_reg)
            for tick in ax.get_yticklabels():
                tick.set_fontproperties(font_reg)
            sns.despine(ax=ax)

        for s_idx, (sigma_label, sigma) in enumerate(levels):
            style = SIGMA_SERIES_STYLE[s_idx % len(SIGMA_SERIES_STYLE)]
            f_star, hamm = _optimum_series(
                base=base,
                target=target,
                n_envs=n_envs,
                sigma=sigma,
                amplitude=amplitude,
                period=period,
                seed=seed,
                row_index=s_idx,
                phases=phases,
                capacity_phase=capacity_phase,
            )
            short_label = [
                r"$\sigma=0$",
                r"$\sigma=0.5A$",
                r"$\sigma=2A$",
            ][s_idx]
            (line_f,) = ax_f.plot(
                t_axis,
                f_star,
                label=short_label,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.5,
                markersize=3.5,
                markevery=max(1, n_envs // 15),
                zorder=3,
            )
            ax_h.plot(
                t_axis,
                hamm,
                label=short_label,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=1.5,
                markersize=3.5,
                markevery=max(1, n_envs // 15),
                zorder=3,
            )
            if legend_handles is None:
                legend_handles = []
                legend_labels = []
            if r == 0:
                legend_handles.append(line_f)
                legend_labels.append(short_label)

        # Bold row factor; metric as secondary line in regular weight via annotation
        ax_f.set_ylabel(
            ROW_LABELS[target] + "\n" + r"$f(\mathbf{x}^\star,t)$",
            fontproperties=font_row,
        )
        ax_h.set_ylabel(
            ROW_LABELS[target] + "\n" + r"$d_H(\mathbf{x}^\star_{t-1},\mathbf{x}^\star_t)$",
            fontproperties=font_row,
        )
        ax_f.set_xlim(-0.5, n_envs - 0.5)
        ax_h.set_xlim(-0.5, n_envs - 0.5)
        ax_h.set_ylim(-0.2, n + 0.2)
        ax_h.set_yticks(np.arange(0, n + 1))

        if r == 0:
            ax_f.set_title(r"Optimum fitness $f(\mathbf{x}^\star,t)$", fontproperties=font_title)
            ax_h.set_title(r"Hamming distance of consecutive optima", fontproperties=font_title)
        if r == n_rows - 1:
            ax_f.set_xlabel(r"$t$", fontproperties=font_reg)
            ax_h.set_xlabel(r"$t$", fontproperties=font_reg)

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            prop=font_leg,
            bbox_to_anchor=(0.5, 0.995),
        )

    fig.suptitle(
        "Optimum trajectories under recurrent + noise dynamics",
        fontproperties=font_sup,
        y=1.04,
    )
    fig.text(
        0.5,
        0.005,
        r"Hamming distance undefined at $t=0$ (no previous optimum)",
        ha="center",
        fontproperties=font_note,
        color="0.35",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "optimum_metrics.pdf"
    png_path = out_dir / "optimum_metrics.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=200)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return pdf_path, png_path
