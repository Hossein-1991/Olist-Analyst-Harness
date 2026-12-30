"""Test the loop and the sandbox with a pretend model, so no GPU is needed."""
import pandas as pd
import pytest

from exam.questions import Question
from exam.run_exam import run_exam
from harness.agent import read_reply, run_agent
from harness.model import Reply
from harness.sandbox import Sandbox


class PretendModel:
    """Says the given texts, one after the other."""
    name = "pretend"

    def __init__(self, *texts):
        self.texts = list(texts)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([m["content"] for m in messages])
        return Reply(self.texts.pop(0), tokens_in=10, tokens_out=5)


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox({"orders": pd.DataFrame({"price": [10, 20]})}, timeout=10)


def code(text):
    return f"```python\n{text}\n```"


# ---------- sandbox ----------

def test_sandbox_returns_printed_text(sandbox):
    assert sandbox.run("print(orders['price'].sum())") == "30"


def test_sandbox_reports_the_error_and_line(sandbox):
    result = sandbox.run("x = 1\nprint(orders['cost'])")
    assert "KeyError" in result and "line 2" in result


def test_sandbox_reports_broken_syntax(sandbox):
    assert "SyntaxError" in sandbox.run("print(")


def test_sandbox_stops_endless_code():
    assert "stopped after 2 seconds" in Sandbox({}, timeout=2).run("while True: pass")


def test_sandbox_starts_fresh_every_time(sandbox):
    sandbox.run("orders['price'] = 0")
    assert sandbox.run("print(orders['price'].sum())") == "30"


def test_sandbox_does_not_pass_on_secrets(sandbox, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    assert sandbox.run("import os; print(os.environ.get('HF_TOKEN'))") == "None"


# ---------- reading the model's reply ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Let me look.\n```python\nprint(1)\n```", ("code", "print(1)\n")),
        ("ANSWER: 42", ("answer", "42")),
        ("**ANSWER:** 2017-01", ("answer", "2017-01")),
        ("**ANSWER: 1,234.50**", ("answer", "1,234.50")),
        ("I think it is 42.", ("unclear", None)),
        ("```python\nprint(1)", ("unclear", None)),  # cut off before the end
    ],
)
def test_read_reply(text, expected):
    assert read_reply(text) == expected


# ---------- loop ----------

def test_agent_runs_code_then_answers(sandbox):
    model = PretendModel(code("print(orders['price'].sum())"), "ANSWER: 30")
    log = run_agent("Total?", model, sandbox, "instructions")
    assert (log["answer"], log["steps"], log["code_runs"]) == ("30", 2, 1)
    assert model.seen[1][-1] == "Result:\n30"  # the model saw the result


def test_agent_can_repair_an_error(sandbox):
    model = PretendModel(code("print(orders['cost'])"), code("print(orders['price'].sum())"), "ANSWER: 30")
    log = run_agent("Total?", model, sandbox, "instructions")
    assert "KeyError" in model.seen[1][-1]
    assert log["answer"] == "30"


def test_invented_result_is_removed(sandbox):
    model = PretendModel(code("print(orders['price'].sum())") + "\nResult: 999\nANSWER: 999", "ANSWER: 30")
    log = run_agent("Total?", model, sandbox, "instructions")
    assert log["answer"] == "30"
    assert not any("999" in text for text in model.seen[1])


def test_agent_stops_after_max_steps(sandbox):
    model = PretendModel(*["Hmm."] * 3)
    log = run_agent("Total?", model, sandbox, "instructions", max_steps=3)
    assert log["answer"] is None and log["steps"] == 3


# ---------- whole exam ----------

def test_exam_continues_after_a_stop_and_hides_the_trap(sandbox, tmp_path):
    questions = [Question(1, "lost rows", "First?", None), Question(2, "none", "Second?", None)]
    run_exam("basic", questions[:1], PretendModel("ANSWER: 1"), sandbox, "instructions", tmp_path)
    model = PretendModel("ANSWER: 2")  # only one reply left: question 1 must be skipped
    logs = run_exam("basic", questions, model, sandbox, "instructions", tmp_path)
    assert {k: v["answer"] for k, v in logs.items()} == {1: "1", 2: "2"}
    assert model.seen == [["instructions", "Second?"]]


def test_exam_does_not_mix_models(sandbox, tmp_path):
    question = [Question(1, "none", "First?", None)]
    run_exam("basic", question, PretendModel("ANSWER: 1"), sandbox, "instructions", tmp_path)
    other = PretendModel()
    other.name = "another"
    with pytest.raises(ValueError, match="pretend"):
        run_exam("basic", question, other, sandbox, "instructions", tmp_path)
