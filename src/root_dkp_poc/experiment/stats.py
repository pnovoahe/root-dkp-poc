"""Paired nonparametric statistical tests."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np
from scipy import stats


@dataclass
class PairwiseResult:
    a: str
    b: str
    statistic: float
    p_raw: float
    p_holm: float
    significant_05: bool
    significant_01: bool


@dataclass
class StatReport:
    names: list[str]
    means: np.ndarray
    stds: np.ndarray
    ranks: np.ndarray
    friedman_stat: float
    friedman_p: float
    pairwise: list[PairwiseResult]

    def stars(self, name: str, reference: str | None = None) -> str:
        """Significance vs best mean (or reference) after Holm correction."""
        if reference is None:
            reference = self.names[int(np.argmax(self.means))]
        if name == reference:
            return ""
        for pr in self.pairwise:
            pair = {pr.a, pr.b}
            if pair == {name, reference}:
                if pr.significant_01:
                    return "**"
                if pr.significant_05:
                    return "*"
                return ""
        return ""


def _holm(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjustment."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.zeros(m, dtype=float)
    prev = 0.0
    for i, idx in enumerate(order):
        adj = min(1.0, (m - i) * pvals[idx])
        adj = max(prev, adj)
        adjusted[idx] = adj
        prev = adj
    return adjusted.tolist()


def friedman_wilcoxon_holm(matrix: np.ndarray, names: Iterable[str]) -> StatReport:
    """
    matrix: shape (n_runs, n_algorithms), paired by rows.
    """
    names = list(names)
    X = np.asarray(matrix, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("matrix shape must be (n_runs, n_algorithms)")

    means = X.mean(axis=0)
    stds = X.std(axis=0, ddof=1) if X.shape[0] > 1 else np.zeros(X.shape[1])

    # Higher is better → rank 1 is best (rankdata on -X)
    row_ranks = np.apply_along_axis(
        lambda row: stats.rankdata(-row, method="average"), 1, X
    )
    mean_ranks = row_ranks.mean(axis=0)

    if X.shape[1] >= 3 and not np.allclose(X, X[:, :1]):
        friedman_stat, friedman_p = stats.friedmanchisquare(
            *[X[:, j] for j in range(X.shape[1])]
        )
    elif X.shape[1] >= 3:
        friedman_stat, friedman_p = 0.0, 1.0
    else:
        friedman_stat, friedman_p = float("nan"), 1.0

    pairwise: list[PairwiseResult] = []
    raw_p: list[float] = []
    pairs: list[tuple[str, str, float, float]] = []
    for i, j in combinations(range(len(names)), 2):
        # Wilcoxon signed-rank on paired differences; zero_method="wilcox"
        diff = X[:, i] - X[:, j]
        if np.allclose(diff, 0):
            stat, p = 0.0, 1.0
        else:
            try:
                stat, p = stats.wilcoxon(X[:, i], X[:, j], zero_method="wilcox", alternative="two-sided")
            except ValueError:
                stat, p = 0.0, 1.0
        pairs.append((names[i], names[j], float(stat), float(p)))
        raw_p.append(float(p))

    if friedman_p < 0.05 and raw_p:
        holm_p = _holm(raw_p)
    else:
        holm_p = [1.0] * len(raw_p)

    for (a, b, stat, p), ph in zip(pairs, holm_p):
        pairwise.append(
            PairwiseResult(
                a=a,
                b=b,
                statistic=stat,
                p_raw=p,
                p_holm=ph,
                significant_05=ph < 0.05,
                significant_01=ph < 0.01,
            )
        )

    return StatReport(
        names=names,
        means=means,
        stds=stds,
        ranks=mean_ranks,
        friedman_stat=float(friedman_stat),
        friedman_p=float(friedman_p),
        pairwise=pairwise,
    )


def format_markdown_table(report: StatReport) -> str:
    lines = [
        f"Friedman χ²={report.friedman_stat:.4f}, p={report.friedman_p:.4g}",
        "",
        "| Predictor | Mean Fa | Std | Friedman rank |",
        "|---|---:|---:|---:|",
    ]
    best = report.names[int(np.argmax(report.means))]
    for i, name in enumerate(report.names):
        mark = report.stars(name, best)
        lines.append(
            f"| {name}{mark} | {report.means[i]:.4f} | {report.stds[i]:.4f} | {report.ranks[i]:.3f} |"
        )
    lines.append("")
    lines.append("Pairwise Wilcoxon (Holm-adjusted):")
    for pr in report.pairwise:
        sig = "**" if pr.significant_01 else ("*" if pr.significant_05 else "ns")
        lines.append(
            f"- {pr.a} vs {pr.b}: p_raw={pr.p_raw:.4g}, p_holm={pr.p_holm:.4g} ({sig})"
        )
    return "\n".join(lines)


def format_latex_table(report: StatReport, caption: str = "Paired predictor comparison") -> str:
    best = report.names[int(np.argmax(report.means))]
    rows = []
    for i, name in enumerate(report.names):
        mark = report.stars(name, best)
        rows.append(
            f"{name}{mark} & {report.means[i]:.2f} & {report.stds[i]:.2f} & {report.ranks[i]:.2f} \\\\"
        )
    body = "\n".join(rows)
    return f"""\\begin{{table}}[ht]
\\centering
\\caption{{{caption}. Friedman $p={report.friedman_p:.4g}$.
Significance vs best: *$p<0.05$, **$p<0.01$ (Wilcoxon + Holm).}}
\\begin{{tabular}}{{lccc}}
\\toprule
Predictor & Mean $F^a$ & Std & Rank \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
