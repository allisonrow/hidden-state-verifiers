"""Render vector figures from the saved evaluation and follow-up results."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory


PAPER = Path(__file__).resolve().parent
ANALYSIS = PAPER.parent / "artifacts" / "analysis"
FIGURES = PAPER / "figures"

INK = "#222222"
MUTED = "#595959"

STYLE = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": "#9b9b9b",
    "axes.labelcolor": INK,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
}

CONFIGURATIONS = (
    ("qwen3-4b-nonthinking", "4B, thinking disabled"),
    ("qwen3-1.7b-nonthinking", "1.7B, thinking disabled"),
    ("qwen3-1.7b-thinking", "1.7B, thinking enabled"),
)


def save(fig, filename: str) -> None:
    fig.savefig(FIGURES / filename, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def method_diagram() -> None:
    """Redraw the poster's methods diagram at column width, in the paper's vocabulary.

    Drawn at its printed size in Linux Biolinum, the paper's sans-serif font, with no text below 7.5 pt,
    the same font and floor as Figures 2 to 4.
    """
    import subprocess
    from matplotlib import font_manager

    for name in ("LinBiolinum_R.otf", "LinBiolinum_RB.otf"):
        found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if not found:
            raise FileNotFoundError(f"{name} not found by kpsewhich; install the TeX libertine package.")
        font_manager.fontManager.addfont(found)
    with plt.rc_context({"font.family": "Linux Biolinum O", "pdf.fonttype": 42}):
        _draw_method_diagram()


def _draw_method_diagram() -> None:
    hidden, control = "#257DE0", "#F47230"  # the poster's colors for the two verifiers
    width, height = 3.33, 2.97  # one ACM column
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    size = 8  # headings; all other text is 7.5 pt
    small = 7.5

    def box(x0, y0, x1, y1, edge, fill="white", lw=0.9):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor=fill, edgecolor=edge, linewidth=lw))

    def arrow(start, end, color=MUTED):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color,
                    "linewidth": 0.9, "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})

    def heading(x, y, bold, rest):
        """Bold lead-in followed by plain text, centered as one line."""
        lead = ax.text(0, y, bold, ha="left", va="center", fontsize=size, fontweight="bold")
        tail = ax.annotate(" " + rest, xy=(1, 0.5), xycoords=lead, ha="left", va="center", fontsize=size)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        to_data = ax.transData.inverted()
        x0 = to_data.transform(lead.get_window_extent(renderer).p0)[0]
        x1 = to_data.transform(tail.get_window_extent(renderer).p1)[0]
        lead.set_x(x - (x1 - x0) / 2)

    def marker(x, y, label):
        ax.text(x, y, label, ha="center", va="center", color="white", fontsize=small, fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.12", "facecolor": hidden, "edgecolor": "none"})

    # Generation.
    box(0.03, 2.68, width - 0.03, 2.94, "#9b9b9b", "#f5f5f5")
    heading(width / 2, 2.81, "Generate:", "Qwen3 writes eight candidates per problem")

    # Hidden-state pass: one candidate's tokens (columns) by layers (rows).
    box(0.17, 0.99, width - 0.03, 2.56, hidden, "#f4f8fd", lw=0.8)
    heading((0.17 + width) / 2, 2.465, "Hidden-state pass:", "re-read each candidate through Qwen3")
    left, top, cw, rh = 0.50, 2.22, 0.146, 0.098
    prompt_cols, solution_end, answer_end, columns = 3, 13, 17, 18
    for column in range(columns):
        if column in (solution_end, answer_end):
            color = hidden
        elif column == prompt_cols:
            color = "#92bef0"
        elif prompt_cols < column < solution_end:
            color = "#d3e5f9"
        else:
            color = "#e3e3e3"
        for layer in range(5):
            ax.add_patch(Rectangle((left + column * cw + 0.008, top - (layer + 1) * rh + 0.008),
                                   cw - 0.016, rh - 0.016, facecolor=color, edgecolor="none"))
    for first, last, label in ((0, 4, "Prompt"), (4, 14, "Worked solution"), (14, 18, "Answer")):
        ax.text(left + (first + last) / 2 * cw, top + 0.075, label, ha="center", va="center", fontsize=small)
    ax.text(left - 0.09, top - 2.5 * rh, "Layers", ha="center", va="center", rotation=90, fontsize=small)

    bottom = top - 5 * rh
    x_prompt, x_solution, x_answer = (left + (i + 0.5) * cw for i in (prompt_cols, solution_end, answer_end))
    mean_left, mean_right = left + 4 * cw + 0.01, left + 14 * cw - 0.01
    ax.plot([mean_left, mean_left, mean_right, mean_right], [bottom - 0.03, bottom - 0.08, bottom - 0.08, bottom - 0.03],
            color=hidden, linewidth=0.8)
    for x in (x_solution, x_answer):
        ax.plot([x, x], [bottom - 0.02, bottom - 0.115], color=hidden, linewidth=0.8)
    ax.plot([x_prompt, x_prompt], [bottom - 0.02, bottom - 0.28], color=hidden, linewidth=0.8)
    ax.plot([x_solution, x_solution], [bottom - 0.24, bottom - 0.28], color=hidden, linewidth=0.8)
    ax.annotate("", xy=(x_solution, bottom - 0.28), xytext=(x_prompt, bottom - 0.28),
                arrowprops={"arrowstyle": "<|-|>", "color": hidden, "linewidth": 0.8, "mutation_scale": 5,
                            "shrinkA": 0, "shrinkB": 0})
    marker(x_solution, bottom - 0.175, "1")
    marker(x_answer, bottom - 0.175, "2")
    marker((mean_left + mean_right) / 2, bottom - 0.08, "3")
    marker((x_prompt + x_solution) / 2, bottom - 0.28, "4")

    key_top = bottom - 0.45
    for column, row, label, text in ((0, 0, "1", "End of worked solution"), (1, 0, "2", "End of answer"),
                                     (0, 1, "3", "Mean over worked solution"),
                                     (1, 1, "4", "Solution end \u2212 prompt end")):
        x, y = 0.30 + column * 1.50, key_top - row * 0.165
        marker(x, y, label)
        ax.text(x + 0.09, y, text, ha="left", va="center", fontsize=small)

    # The two verifiers. The control box is wider, because its feature list is the longer label.
    mid = (0.17 + width) / 2
    split = mid + 0.12
    control_center = (0.17 + split - 0.04) / 2
    hidden_center = (split + 0.04 + width - 0.03) / 2
    box(0.17, 0.40, split - 0.04, 0.90, control, "#fff4ec")
    box(split + 0.04, 0.40, width - 0.03, 0.90, hidden, "#edf4fd")
    ax.text(control_center, 0.79, "Control verifier", ha="center", va="center",
            fontsize=size, fontweight="bold")
    ax.text(control_center, 0.585, "Sentence and token embeddings,\nlength, mean token log probability",
            ha="center", va="center", fontsize=small, linespacing=1.2)
    ax.text(hidden_center, 0.79, "Hidden-state verifier", ha="center", va="center",
            fontsize=size, fontweight="bold")
    ax.text(hidden_center, 0.585, "Control features\n+ PCA of the four summaries",
            ha="center", va="center", fontsize=small, linespacing=1.2)

    # Scoring and selection.
    box(0.03, 0.03, width - 0.03, 0.32, "#9b9b9b", "#f5f5f5")
    heading(width / 2, 0.175, "Select:", "each verifier returns its top-scoring candidate")

    ax.plot([0.10, 0.10], [2.68, 0.64], color=control, linewidth=0.9, solid_capstyle="projecting")
    arrow((0.10, 0.64), (0.165, 0.64), control)
    arrow(((mid + width) / 2, 2.68), ((mid + width) / 2, 2.565), hidden)
    arrow((hidden_center, 0.99), (hidden_center, 0.905), hidden)
    for x in (control_center, hidden_center):
        arrow((x, 0.40), (x, 0.325), MUTED)
    save(fig, "method.pdf")


# Figures 2 to 4 share one style, set here. Colors follow Figure 1 and the poster: one color per
# selection rule, and a series derived from a verifier uses that verifier's color with a dashed line.
# Every figure is drawn at its printed size (one ACM sigconf column), so the font sizes below are the
# printed sizes. Figure 5 (training-size.pdf) uses the same style. The older STYLE above is only the
# base for Figure 1, which sets its own font inside method_diagram().
COLUMN = 3.33
THRESHOLD = 0.01  # a practical gain: one percentage point
HIDDEN = "#257DE0"  # hidden-state verifier
CONTROL = "#F47230"  # control verifier and the control-weighted vote
MAJORITY = "#00B894"  # majority vote
TEXT = "#1F1F1F"  # all text, the thinking-mode response
SOFT = "#6B6B6B"  # axes, reference lines, direction cues
ORACLE = "#9A9A9A"  # oracle accuracy, a bound rather than a rule
HAIRLINE = "#E4E4E4"  # grid
TEXT_SIZE = 7.5  # ticks, axis labels, legend, and annotations
TITLE_SIZE = 8
MODELS = (("qwen3-4b-nonthinking", "Qwen3-4B"), ("qwen3-1.7b-nonthinking", "Qwen3-1.7B"))


def paper_style() -> dict:
    """Linux Biolinum, the sans-serif companion of the paper's Libertine text font, found through TeX."""
    for name in ("LinBiolinum_R.otf", "LinBiolinum_RB.otf"):
        found = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
        if not found:
            raise FileNotFoundError(f"{name} not found by kpsewhich; install the TeX libertine package, "
                                    "so the figures use the paper's font.")
        font_manager.fontManager.addfont(found)
    family = "Linux Biolinum O"
    return {
        "pdf.fonttype": 42,
        "font.family": family,
        "font.size": TEXT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 4,
        "axes.labelsize": TEXT_SIZE,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": SOFT,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.fontsize": TEXT_SIZE,
        "legend.frameon": False,
        "text.color": TEXT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.labelsize": TEXT_SIZE,
        "ytick.labelsize": TEXT_SIZE,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }


def place_axes(fig, axes, left: float, right: float, top: float, bottom: float, gap: float) -> None:
    """Fix the margins in inches so the three figures line up when printed."""
    width, height = fig.get_size_inches()
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - top / height,
                        bottom=bottom / height, hspace=gap / ((height - top - bottom - gap * (len(axes) - 1)) / len(axes)))


def top_legend(fig, handles, ncol: int) -> None:
    """The legend sits centered above the panels."""
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
               handlelength=2.2, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.15)


def interval_handle(color: str, label: str) -> Line2D:
    """Legend entry drawn like the plotted estimates, whose white edge keeps them at the same size."""
    return Line2D([], [], color=color, lw=1.2, marker="o", ms=4, mec="white", mew=0.6, label=label)


def interval_rows(ax, rows, color: str, count_header: str | None) -> None:
    """Rows of estimates with paired 95% intervals, in percentage points, with a count column on the right."""
    for index, (label, interval, count) in enumerate(rows):
        estimate, low, high = (100 * interval[field] for field in ("estimate", "low", "high"))
        ax.plot([low, high], [index, index], color=color, lw=1.2, solid_capstyle="butt", zorder=3)
        ax.plot([estimate], [index], marker="o", ms=4, color=color, mec="white", mew=0.6, zorder=4)
        ax.text(1.03, index, f"{count:,}", transform=ax.get_yaxis_transform(), ha="left", va="center")
    ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=HAIRLINE, lw=0.5)
    ax.axvline(0, color=SOFT, lw=0.7, zorder=2)
    if count_header:
        ax.text(1.03, -0.75, count_header, transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                color=SOFT, linespacing=1.0)


def direction_cues(ax, left: str, right: str) -> None:
    """Say which side of zero favors which rule, just under the tick labels."""
    cue = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(-1.2, -0.36, f"← {left}", transform=cue, ha="right", va="top", color=SOFT)
    ax.text(1.2, -0.36, f"{right} →", transform=cue, ha="left", va="top", color=SOFT)


def ranking_effects(arms: dict) -> None:
    """Figure 2: the ranking gain from hidden states, on held-out MATH subjects and on ZebraLogic."""
    panels = (("math_held_out", "MATH held-out subjects"),
              ("logic_transfer", "ZebraLogic, verifiers trained on MATH"))
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.3), sharex=True)
    place_axes(fig, axes, left=0.86, right=0.5, top=0.46, bottom=0.56, gap=0.32)
    for ax, (key, title), header in zip(axes, panels, ("Mixed\nproblems", None)):
        rows = []
        for arm, label in MODELS:
            ranking = arms[arm][key]["ranking"]
            if ranking["difference"]["problems"] != ranking["mixed_problems"]:
                raise ValueError(f"{arm} {key}: the interval does not cover every mixed problem.")
            rows.append((label, ranking["difference"], ranking["mixed_problems"]))
        interval_rows(ax, rows, HIDDEN, header)
        ax.axvline(100 * THRESHOLD, color=SOFT, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax.set_title(title)
    axes[-1].set_xlim(-27, 12)
    axes[-1].set_xticks(range(-25, 11, 5))
    axes[-1].set_xlabel("Gain in ranking accuracy from hidden states\n(percentage points)")
    top_legend(fig, [interval_handle(HIDDEN, "Estimate, paired 95% interval"),
                     Line2D([], [], color=SOFT, lw=0.8, ls=(0, (3, 2)), label="+1-point threshold")], 2)
    save(fig, "ranking-effects.pdf")


def selection_by_correct_count(diagnostic: dict) -> None:
    """Figure 3: hidden-state verifier minus majority vote on held-out MATH, by number of correct candidates."""
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.6), sharex=True)
    place_axes(fig, axes, left=0.86, right=0.5, top=0.46, bottom=0.62, gap=0.32)
    for ax, (arm, label), header in zip(axes, MODELS, ("Problems", None)):
        rows = []
        for group in diagnostic[arm]["mixed_bins"]:
            lower, upper = group["correct_count_range"]
            name = f"{lower} of 8 correct" if lower == upper else f"{lower}–{upper} of 8 correct"
            if group["residual_minus_majority"]["problems"] != group["problems"]:
                raise ValueError(f"{arm} {name}: the interval does not cover every problem in the group.")
            rows.append((name, group["residual_minus_majority"], group["problems"]))
        interval_rows(ax, rows, HIDDEN, header)
        ax.set_title(f"{label}, MATH held-out subjects")
    axes[-1].set_xlim(-32, 50)
    axes[-1].set_xticks(range(-30, 46, 15))
    direction_cues(axes[-1], "majority vote better", "hidden-state verifier better")
    axes[-1].set_xlabel("Selection accuracy, hidden-state verifier minus majority vote\n(percentage points)",
                        labelpad=13)
    top_legend(fig, [interval_handle(HIDDEN, "Estimate, paired 95% interval")], 1)
    save(fig, "selection-by-correct-count.pdf")


def accuracy_compute(arm: dict, equal_budget: dict) -> None:
    """Figure 4: accuracy against T4 GPU cost for Qwen3-4B, with one thinking-mode response per problem."""
    panels = (("math", "MATH", "problems", (0.55, 0.95), (0.6, 0.7, 0.8, 0.9)),
              ("logic", "ZebraLogic", "puzzles", (0.15, 0.95), (0.2, 0.4, 0.6, 0.8)))
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 3.75), sharex=True)
    place_axes(fig, axes, left=0.42, right=0.08, top=0.72, bottom=0.40, gap=0.34)
    for ax, (domain, title, noun, ylim, yticks) in zip(axes, panels):
        cost = arm["cost"][domain]
        panel = arm["panel"][domain]["selection"]
        budget = equal_budget[domain]
        rules = {row["rule"]: row for row in budget["rules"]}
        thinking = cost["thinking_comparator"]
        generation = {int(n): seconds for n, seconds in cost["generation_seconds_per_problem_by_prefix"].items()}
        if budget["budget_t4_seconds_per_problem"] != thinking["generation_seconds_per_problem"]:
            raise ValueError(f"{domain}: the budget is not the thinking-mode response's cost.")
        if budget["thinking_accuracy"] != thinking["accuracy"] or budget["problems"] != cost["problems"]:
            raise ValueError(f"{domain}: the follow-up and the evaluation disagree on the thinking-mode response.")
        for rule in ("majority", "control_weighted"):
            if rules[rule]["t4_seconds_per_problem"] != generation[rules[rule]["candidates"]]:
                raise ValueError(f"{domain}: {rule} at the budget is not priced at its generation cost.")

        def curve(rule: str) -> list[tuple[float, float]]:
            """Saved prefixes (1, 2, 4, 8, 16 candidates) plus the largest prefix within the budget."""
            points = {int(n): (generation[int(n)], row["accuracy"][rule]) for n, row in panel.items()}
            if rule in rules:
                points[rules[rule]["candidates"]] = (rules[rule]["t4_seconds_per_problem"], rules[rule]["accuracy"])
            return [points[n] for n in sorted(points)]

        hidden = rules["residual"]
        if panel["8"]["accuracy"]["residual"] != cost["accuracy"]["residual_at_8"]:
            raise ValueError(f"{domain}: two saved values for the hidden-state verifier at eight disagree.")
        hidden_points = [(cost["verifier_path_seconds_per_problem"], cost["accuracy"]["residual_at_8"]),
                         (hidden["t4_seconds_per_problem"], hidden["accuracy"])]
        limit = thinking["generation_seconds_per_problem"]

        ax.set_title(f"{title} ({budget['problems']} {noun})")
        ax.grid(axis="y", color=HAIRLINE, lw=0.5)
        ax.axvline(limit, color=SOFT, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        # Curve markers have no edge, so the budget markers below, drawn larger with a white edge,
        # are visibly larger at print size (an edge in the series color would add a point to every marker).
        ax.plot(*zip(*curve("oracle")), color=ORACLE, lw=1.2, marker="o", ms=2.6, mew=0, zorder=2)
        # Majority vote's markers are larger, so they stay visible where the two votes coincide.
        ax.plot(*zip(*curve("majority")), color=MAJORITY, lw=1.2, marker="o", ms=3.6, mew=0, zorder=3)
        ax.plot(*zip(*curve("control_weighted")), color=CONTROL, lw=1.2, ls=(0, (3.5, 1.8)), marker="s",
                ms=2.6, mew=0, zorder=3)
        # The budget points of all three rules are drawn larger than the others.
        for (x, y), size in zip(hidden_points, (3.8, 5.0)):
            ax.plot(x, y, color=HIDDEN, marker="D", ms=size, mec="white", mew=0.6, zorder=5)
        # Majority vote's budget marker is drawn last, in front: on ZebraLogic the two votes sit only
        # about 3 pt apart at the same cost, and the white edge keeps the orange square visible above it.
        for rule, color, marker, size, z in (("control_weighted", CONTROL, "s", 5.2, 4.0),
                                             ("majority", MAJORITY, "o", 6.0, 4.5)):
            row = rules[rule]
            ax.plot(row["t4_seconds_per_problem"], row["accuracy"], marker=marker, ms=size, color=color,
                    mec="white", mew=0.6, zorder=z)
        # Candidate counts for the hidden-state verifier, whose two points have no curve to place them.
        ax.annotate("8", hidden_points[0], xytext=(0, -4.5), textcoords="offset points", ha="center", va="top")
        ax.annotate(str(hidden["candidates"]), hidden_points[1], xytext=(-4.5, 0), textcoords="offset points",
                    ha="right", va="center")
        ax.plot(limit, thinking["accuracy"], marker="*", ms=8.5, color=TEXT, mec="white", mew=0.5, zorder=6)

        # The gap between the thinking-mode response and the most accurate plotted rule at the budget.
        plotted = ("majority", "control_weighted", "residual")
        best = max(plotted, key=lambda rule: rules[rule]["accuracy"])
        gap = rules[best]["thinking_minus_rule"]
        ax.plot([limit - 3, limit + 3], [rules[best]["accuracy"]] * 2, color=TEXT, lw=0.7, zorder=6)
        ax.plot([limit, limit], [rules[best]["accuracy"], thinking["accuracy"]], color=TEXT, lw=0.7, zorder=6)
        middle = (rules[best]["accuracy"] + thinking["accuracy"]) / 2
        ax.text(limit + 6, middle, f"+{100 * gap['estimate']:.1f} [{100 * gap['low']:.1f}, {100 * gap['high']:.1f}]",
                ha="left", va="center")
        # On MATH the label sits under the curves; on ZebraLogic, where the hidden-state verifier's label
        # fills that corner, it sits at the top, right of the thinking-mode star and clear of every line.
        label_y, align = (ylim[0] + 0.02, "bottom") if domain == "math" else (ylim[1] - 0.02, "top")
        ax.text(limit + 6, label_y, f"Budget: {rules['majority']['candidates']} candidates", ha="left",
                va=align, color=SOFT)

        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("Accuracy")
    axes[-1].set_xlim(0, 350)
    axes[-1].set_xticks(range(0, 351, 50))
    axes[-1].set_xlabel("T4 GPU-seconds per problem")
    top_legend(fig, [
        Line2D([], [], color=MAJORITY, lw=1.2, marker="o", ms=3.6, mew=0, label="Majority vote"),
        Line2D([], [], color=CONTROL, lw=1.2, ls=(0, (3.5, 1.8)), marker="s", ms=2.6, mew=0,
               label="Control-weighted vote"),
        Line2D([], [], color=HIDDEN, ls="none", marker="D", ms=4.2, mec="white", mew=0.6, label="Hidden-state verifier"),
        Line2D([], [], color=TEXT, ls="none", marker="*", ms=7.5, label="Thinking-mode response"),
        Line2D([], [], color=ORACLE, lw=1.2, marker="o", ms=2.6, mew=0, label="Oracle accuracy (upper bound)"),
    ], 2)
    save(fig, "accuracy-compute.pdf")


def training_size() -> None:
    """Figure 5: the ranking gain in training cross-validation by training-set size, in the style of Figures 2 to 4.

    Both lines are hidden-state gains, so both use the hidden-state verifier's blue, as in Figure 2, and the
    two models are told apart by marker and line style.
    """
    fig, ax = plt.subplots(figsize=(COLUMN, 2.25))
    place_axes(fig, [ax], left=0.42, right=0.12, top=0.30, bottom=0.40, gap=0)
    sizes = ()
    handles = []
    # The two models are nudged apart on the x axis so their range bars do not overlap.
    for (key, _), label, marker, style, nudge in zip(CONFIGURATIONS[:2], ("Qwen3-4B", "Qwen3-1.7B"),
                                                     ("o", "D"), ("-", (0, (3.5, 1.8))), (-6, 6)):
        path = ANALYSIS / "training-cv" / f"{key}-pooled-learning-curve.json"
        rows = json.loads(path.read_text())["learning_curve"]["points"]
        differences = defaultdict(list)
        for row in rows:
            differences[round(row["training_problems_per_fold"])].append(100 * row["difference"])
        sizes = sorted(differences)
        values = [mean(differences[size]) for size in sizes]
        bars = ax.errorbar([size + nudge for size in sizes], values, color=HIDDEN, lw=1.2, ls=style, marker=marker, ms=4,
                           mec="white", mew=0.6, capsize=2, elinewidth=0.8, zorder=3,
                           yerr=[[v - min(differences[s]) for s, v in zip(sizes, values)],
                                 [max(differences[s]) - v for s, v in zip(sizes, values)]])
        bars[-1][0].set_linestyle("-")
        handles.append(Line2D([], [], color=HIDDEN, lw=1.2, ls=style, marker=marker, ms=4, mec="white",
                              mew=0.6, label=label))
    ax.set_xticks(sizes)
    ax.set_ylim(0, 11.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("Training problems per fold")
    ax.set_ylabel("Ranking gain (points)")
    ax.grid(axis="y", color=HAIRLINE, lw=0.5)
    top_legend(fig, handles, 2)
    save(fig, "training-size.pdf")


def main() -> None:
    saved_summary = (ANALYSIS / "evaluation" / "summary.json").read_bytes()
    summary = json.loads(saved_summary)
    followup = json.loads((ANALYSIS / "followup" / "saved-predictions.json").read_text())
    if hashlib.sha256(saved_summary).hexdigest() != followup["inputs"]["summary.json"]:
        raise ValueError("The follow-up was calculated from a different evaluation summary.")

    primary_arms = {arm["arm"]: arm for arm in summary["arms"] if arm["role"] == "primary"}
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        method_diagram()
    with plt.rc_context(paper_style()):
        training_size()
        ranking_effects(primary_arms)
        selection_by_correct_count(followup["selection_diagnostic"])
        accuracy_compute(primary_arms["qwen3-4b-nonthinking"], followup["equal_thinking_budget"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIGURES)
    FIGURES = parser.parse_args().out
    main()
