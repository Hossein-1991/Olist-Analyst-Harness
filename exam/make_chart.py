"""Grade the saved results of both exams and draw the chart for the README.

Run from the project folder:  python -m exam.make_chart
"""
from pathlib import Path

import matplotlib.pyplot as plt

from exam.compare import load_results, summary
from exam.final_questions import FINAL_QUESTIONS
from exam.questions import QUESTIONS
from harness.data import FILES, download, load_tables

ROOT = Path(__file__).resolve().parent.parent
VERSIONS = ["basic", "definitions", "checks", "both"]
LABELS = ["Basic harness", "+ definitions", "+ checks", "+ both"]
INK, GRAY, GRID = "#191919", "#666666", "#e3e3e3"
PRACTICE_COLOR, FINAL_COLOR = "#257de0", "#f47230"


def draw(practice, final, file):
    """`practice` and `final` are lists: correct answers per version."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8, 4.3), dpi=200)
    height = 0.3
    rows = range(len(VERSIONS))

    for offset, values, color, name in [
        (-0.17, practice, PRACTICE_COLOR, "Practice exam (used to improve the harness)"),
        (0.17, final, FINAL_COLOR, "Final exam (new questions)"),
    ]:
        bars = ax.barh([r + offset for r in rows], values, height, color=color, label=name, zorder=2)
        ax.bar_label(bars, padding=5, color=INK, fontsize=10)

    ax.set_yticks(rows, LABELS, fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 20)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Correct answers out of 20", color=GRAY, fontsize=9.5)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", colors=GRAY, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[:].set_visible(False)

    fig.suptitle("Most of the improvement did not carry over to new questions",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.93), ncols=2, frameon=False,
               fontsize=9.5, labelcolor=INK, handlelength=1, handleheight=1, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(file, facecolor="white")
    plt.close(fig)


def main():
    has_files = all((ROOT / "data" / f).exists() for f in FILES.values())
    tables = load_tables(ROOT / "data" if has_files else download())
    practice = summary(load_results(ROOT / "results", VERSIONS, QUESTIONS, tables))
    final = summary(load_results(ROOT / "results" / "final", VERSIONS, FINAL_QUESTIONS, tables))
    print("Practice exam\n", practice, "\n\nFinal exam\n", final, sep="")
    draw(list(practice["correct"]), list(final["correct"]), ROOT / "images" / "results.png")


if __name__ == "__main__":
    main()
