"""Consistent development figures. Plot only aggregate metrics and curves."""

from datetime import timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import FIGURES_DIR
from src.development import BASELINE, COUNTS, FAMILIES

COLORS = {"A": "#345EA5", "B": "#00796B"}
GRAY = "#58626F"


def save(fig, name: str) -> Path:
    path = FIGURES_DIR / "development" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def validation_figures(
    y: pd.Series, scores: dict[str, np.ndarray], results: pd.DataFrame
) -> list[Path]:
    """Separate families to show small A/B differences without overlapping six lines."""
    paths = []
    for roc in (True, False):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained", sharey=True)
        for ax, family in zip(axes, FAMILIES.values()):
            for exp, color in COLORS.items():
                name = f"{family} {exp}"
                if roc:
                    x, tpr, _ = roc_curve(y, scores[name])
                    ax.plot(x, tpr, color=color, label=f"{exp}   AUC {results.loc[name, 'roc_auc']:.3f}")
                else:
                    precision, recall, _ = precision_recall_curve(y, scores[name])
                    ax.step(recall, precision, where="post", color=color,
                            label=f"{exp}   AP {results.loc[name, 'average_precision']:.3f}")
            if roc:
                ax.plot([0, 1], [0, 1], "--", color=GRAY, label="Majority (0.500)")
            else:
                ax.axhline(y.mean(), ls="--", color=GRAY, label=f"Majority AP {y.mean():.3f}")
            ax.set(title=family, xlim=(0, 1.01), ylim=(0, 1.02),
                   xlabel="False positive rate" if roc else "Recall")
            ax.legend(loc="lower right" if roc else "lower left", fontsize=9)
        axes[0].set_ylabel("True positive rate" if roc else "Precision")
        fig.suptitle("Validation ROC curves" if roc else "Validation precision–recall curves")
        paths.append(save(fig, "validation_roc_curves" if roc else "validation_precision_recall"))

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), layout="constrained")
    axes[1, 0].remove()
    panels = [axes[0, 0], *axes[:, 1:].T.flat]
    for ax, (name, row) in zip(panels, results[COUNTS].iterrows()):
        sns.heatmap(row.to_numpy(dtype=int).reshape(2, 2), annot=True, fmt="d", cbar=False,
                    square=True, cmap="Blues", vmin=0, vmax=results[COUNTS].max().max(), ax=ax)
        ax.set(title=name, xlabel="Predicted class", ylabel="Actual class")
    fig.suptitle("Validation confusion matrices at 0.50")
    paths.append(save(fig, "validation_confusion_matrices"))

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    bars = ax.barh(results.index, results.balanced_accuracy,
                   color=[GRAY if n == BASELINE else COLORS[n[-1]] for n in results.index])
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axvline(0.5, color=GRAY, ls="--", lw=1)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Balanced accuracy", title="Validation balanced accuracy at 0.50")
    paths.append(save(fig, "model_performance_comparison"))
    paths.append(paired_plot(results, "Validation with all candidates", "experiment_ab_comparison"))
    return paths


def paired_plot(results: pd.DataFrame, title: str, filename: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=True)
    for ax, metric, label in zip(axes, ["average_precision", "f1", "balanced_accuracy"],
                                ["Average Precision", "F1", "Balanced accuracy"]):
        for i, family in enumerate(FAMILIES.values()):
            values = [results.loc[f"{family} {e}", metric] for e in COLORS]
            ax.plot(values, [i, i], color=GRAY, zorder=1)
            for j, (exp, color) in enumerate(COLORS.items()):
                ax.scatter(values[j], i, color=color, marker=["o", "D"][j], s=55,
                           label=exp if i == 0 else None, zorder=2)
        ax.set(yticks=range(3), yticklabels=list(FAMILIES.values()), xlabel=label)
        ax.grid(axis="x", alpha=.25)
        ax.margins(x=.2, y=.3)
    axes[0].invert_yaxis()
    axes[0].legend(ncols=2, loc="lower left", fontsize=9)
    fig.suptitle(title)
    return save(fig, filename)


def timeline(summary: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    day = timedelta(days=1)
    for row in summary.itertuples():
        segments = [
            ("Training", row.train_start, row.train_end + day, COLORS["B"]),
            ("Purge", row.validation_start - row.purge_days * day, row.validation_start, "#C86D31"),
            ("Fold validation", row.validation_start, row.validation_end + day, COLORS["A"]),
        ]
        for label, start, end, color in segments:
            ax.barh(row.fold, (end - start).days, left=mdates.date2num(start),
                    color=color, height=.58, label=label if row.fold == 1 else None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set(yticks=summary.fold, ylabel="Fold", xlabel="First observed date (2017–18)",
           title="Training cross-validation periods • gaps within periods may lack cohorts")
    ax.invert_yaxis()
    ax.legend(ncols=3, loc="upper right")
    return save(fig, "cross_validation_timeline")


def feature_plot(table: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for design, marker, offset in [("full", "o", -.12), ("reduced", "D", .12)]:
        rows = table.loc[table.design == design]
        ax.errorbar(rows.mean_average_precision, np.arange(len(rows)) + offset,
                    xerr=rows.std_average_precision, fmt=marker, capsize=3,
                    color=GRAY if design == "full" else "#91432B", label=design.capitalize())
    ax.set(yticks=range(len(rows)), yticklabels=rows.model, xlabel="Mean Average Precision ± fold SD",
           title="Feature comparison • four training folds")
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return save(fig, "feature_selection_comparison")


def threshold_plot(curves: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, family in zip(axes, FAMILIES.values()):
        ax.axvline(.5, color=GRAY, ls="--", lw=1)
        for exp, color in COLORS.items():
            data = curves.loc[curves.model == f"{family} {exp}"]
            best = data.loc[data.selected].iloc[0]
            ax.plot(data.threshold, data.balanced_accuracy, color=color,
                    label=f"{exp} at {best.threshold:.2f}")
            ax.scatter(best.threshold, best.balanced_accuracy, color=color)
        ax.set(title=family, xlabel="Probability threshold")
        ax.legend(loc="upper left", fontsize=9)
        ax.margins(y=.35)
    axes[0].set_ylabel("Balanced accuracy")
    fig.suptitle("Validation threshold selection • dashed line at 0.50")
    return save(fig, "threshold_performance")
