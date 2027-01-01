"""Compare the saved results of several harness versions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exam.grading import grade_exam

SILENT = ["trap", "wrong"]


def load_results(folder, versions, questions, tables):
    """Grade every version. Returns one row per version and question."""
    parts = []
    for version in versions:
        logs = json.loads((Path(folder) / f"{version}.json").read_text(encoding="utf-8"))["logs"]
        graded = grade_exam(questions, {int(k): log["answer"] for k, log in logs.items()}, tables)
        graded.insert(0, "version", version)
        for column in ("code_runs", "tokens_in", "tokens_out", "seconds"):
            graded[column] = [logs[str(i)][column] for i in graded["id"]]
        parts.append(graded)
    return pd.concat(parts, ignore_index=True)


def summary(results):
    """One row per version: how good was it, and what did it cost?"""
    groups = results.groupby("version", sort=False)
    return pd.DataFrame({
        "correct": groups["result"].apply(lambda r: (r == "correct").sum()),
        "silent errors": groups["result"].apply(lambda r: r.isin(SILENT).sum()),
        "no answer": groups["result"].apply(lambda r: (r == "no answer").sum()),
        "code runs": groups["code_runs"].sum(),
        "tokens": groups["tokens_in"].sum() + groups["tokens_out"].sum(),
        "seconds": groups["seconds"].sum(),
    })


def correct_by_trap(results):
    """Correct answers for each type of question."""
    correct = results.assign(correct=results["result"] == "correct")
    table = correct.pivot_table(index="trap", columns="version", values="correct", aggfunc="sum", sort=False)
    table["questions"] = results.drop_duplicates("id").groupby("trap").size()
    return table.astype(int)


def by_question(results):
    """Every question in one row, to see what each version changed."""
    return results.pivot(index="id", columns="version", values="result")[list(results["version"].unique())]


def by_change(results, before, after):
    """Which questions did a change fix, and which did it break?"""
    table = by_question(results)
    good_before, good_after = table[before] == "correct", table[after] == "correct"
    return {"fixed": list(table.index[~good_before & good_after]),
            "broken": list(table.index[good_before & ~good_after])}


# ---------- several runs per version ----------

def load_runs(folder, versions, runs, questions, tables):
    """Like load_results, for files such as v1_run2.json. Adds a column `run`."""
    parts = []
    for run in runs:
        names = {f"{version}_run{run}": version for version in versions}
        part = load_results(folder, list(names), questions, tables)
        parts.append(part.assign(version=part["version"].map(names), run=run))
    return pd.concat(parts, ignore_index=True)


def score_per_run(results):
    """Correct answers: one row per version, one column per run, and the average."""
    correct = results.assign(correct=results["result"] == "correct")
    table = correct.pivot_table(index="version", columns="run", values="correct", aggfunc="sum", sort=False)
    table.columns = [f"run {run}" for run in table.columns]
    return table.assign(average=table.mean(axis=1))


def share_correct(results):
    """For every question and version: in which share of the runs was it correct?"""
    correct = results.assign(correct=results["result"] == "correct")
    return correct.pivot_table(index="id", columns="version", values="correct", aggfunc="mean", sort=False)


def gains(results, before, after, repeats=10_000):
    """The gain of `after` in many imaginary exams (bootstrap).

    Every imaginary exam has as many questions as the real one, drawn at random
    from the real questions. The same question can be drawn more than once.
    """
    shares = share_correct(results)
    change = (shares[after] - shares[before]).to_numpy(dtype=float)
    draws = np.random.default_rng(0).choice(change, size=(repeats, len(change)))
    return change.sum(), draws.sum(axis=1)


def difference(results, before, after, repeats=10_000):
    """How many more questions does `after` get right, and how sure are we?

    Returns the real gain and the range that contains 95% of the gains in the
    imaginary exams. If this range contains 0, the gain may be luck.
    """
    gain, imaginary = gains(results, before, after, repeats)
    low, high = np.percentile(imaginary, [2.5, 97.5])
    return round(gain, 1), round(low, 1), round(high, 1)
