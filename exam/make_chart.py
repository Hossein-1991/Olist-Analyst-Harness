"""Grade the saved answers of both experiments and draw the charts for the README.

Run from the project folder:  python -m exam.make_chart
"""
from pathlib import Path

import matplotlib.pyplot as plt

from exam.compare import difference, load_results, load_runs, score_per_run, summary
from exam.final_questions import FINAL_QUESTIONS
from exam.questions import QUESTIONS
from exam.second_final_questions import SECOND_FINAL_QUESTIONS
from harness.data import FILES, download, load_tables

ROOT = Path(__file__).resolve().parent.parent
INK, GRAY, GRID = "#191919", "#666666", "#e3e3e3"
PRACTICE_COLOR, FINAL_COLOR = "#257de0", "#f47230"  # orange always means: new questions

FIRST = {"basic": "Basic harness", "definitions": "+ definitions", "checks": "+ checks", "both": "+ both (version 1)"}
SECOND = {"v1": "Version 1", "v2_no_thinking": "Version 2\nwithout thinking", "v2": "Version 2\nwith thinking"}
RUNS = [1, 2, 3]


def style(ax, labels, highest, step):
    ax.set_yticks(range(len(labels)), labels, fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, highest)
    ax.set_xticks(range(0, highest + 1, step))
    ax.set_xlabel(f"Correct answers out of {highest}", color=GRAY, fontsize=9.5)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", colors=GRAY, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[:].set_visible(False)


def finish(fig, ax, title, file, top):
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    handles, names = ax.get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda i: names[i] == "A single run")  # bars first
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper left", bbox_to_anchor=(0.012, top + 0.03), ncols=2, frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=1, handleheight=1, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(file, facecolor="white")
    plt.close(fig)


def draw_first(practice, final, file):
    """`practice` and `final` are lists: correct answers per version."""
    fig, ax = plt.subplots(figsize=(8, 4.3), dpi=200)
    for offset, values, color, name in [
        (-0.17, practice, PRACTICE_COLOR, "Practice exam (used to improve the harness)"),
        (0.17, final, FINAL_COLOR, "Final exam (new questions)"),
    ]:
        bars = ax.barh([i + offset for i in range(len(values))], values, 0.3, color=color, label=name, zorder=2)
        ax.bar_label(bars, padding=5, color=INK, fontsize=10)
    style(ax, list(FIRST.values()), 20, 5)
    finish(fig, ax, "Version 1: most of the improvement did not carry over to new questions", file, top=0.9)


def draw_second(scores, file):
    """`scores` is the table from score_per_run: one row per version, one column per run."""
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    averages = scores["average"].tolist()
    ax.barh(range(len(averages)), averages, 0.42, color=FINAL_COLOR, label="Average of three runs", zorder=2)
    for number, run in enumerate(c for c in scores.columns if c != "average"):
        # a small shift up or down, so that runs with the same score stay visible
        heights = [i + (number - 1) * 0.1 for i in range(len(averages))]
        ax.scatter(scores[run], heights, s=34, color=INK, edgecolor="white", linewidth=1.2,
                   label="A single run" if number == 0 else None, zorder=3)
    for i, value in enumerate(averages):
        ax.text(0.6, i, f"{value:.1f}", va="center", color=INK, fontsize=11, fontweight="bold")
    style(ax, list(SECOND.values()), 40, 10)
    finish(fig, ax, "Version 2: a clear improvement on 40 new questions", file, top=0.88)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    has_files = all((ROOT / "data" / f).exists() for f in FILES.values())
    tables = load_tables(ROOT / "data" if has_files else download())
    results = ROOT / "results"

    practice = summary(load_results(results, list(FIRST), QUESTIONS, tables))
    final = summary(load_results(results / "final", list(FIRST), FINAL_QUESTIONS, tables))
    print("FIRST EXPERIMENT\n\nPractice exam\n", practice, "\n\nFinal exam\n", final, sep="")
    draw_first(list(practice["correct"]), list(final["correct"]), ROOT / "images" / "first_experiment.png")

    second = load_runs(results / "second_final", list(SECOND), RUNS, SECOND_FINAL_QUESTIONS, tables)
    scores = score_per_run(second)
    print("\n\nSECOND EXPERIMENT\n\nCorrect answers of 40\n", scores.round(1), sep="")
    print("\nTotals of three runs\n", summary(second), sep="")
    for after in ("v2_no_thinking", "v2"):
        average, low, high = difference(second, "v1", after)
        print(f"v1 -> {after}: {average:+} questions of 40 (95% interval {low:+} to {high:+})")
    draw_second(scores, ROOT / "images" / "second_experiment.png")


if __name__ == "__main__":
    main()
