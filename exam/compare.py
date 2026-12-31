"""Compare the saved results of several harness versions."""
import json
from pathlib import Path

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
