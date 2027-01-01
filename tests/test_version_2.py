"""Test the parts that were added in version 2. No GPU needed."""
import pandas as pd
import pytest

from exam.compare import difference, score_per_run
from exam.questions import Question
from exam.run_exam import run_exam_together
from harness.agent import run_agent
from harness.model import Reply
from harness.prompt import build_instructions
from harness.sandbox import Sandbox
from harness.versions import set_up

ORDERS = pd.DataFrame({
    "order_id": range(20),
    "customer_id": range(100, 120),
    "order_purchase_timestamp": pd.to_datetime(["2017-01-15"] * 20),
})
CUSTOMERS = pd.DataFrame({"customer_id": range(119, 99, -1), "state": ["SP", "RJ"] * 10})


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox({"orders": ORDERS, "customers": CUSTOMERS}, more_checks=True)


class PretendModel:
    """Finds its next text by the question, so the order of the batch doesn't matter."""
    name = "pretend"

    def __init__(self, texts):
        self.texts = {question: list(answers) for question, answers in texts.items()}
        self.batches = []

    def __call__(self, messages):
        return Reply(self.texts[messages[1]["content"]].pop(0), 10, 5, "my thoughts")

    def batch(self, conversations):
        self.batches.append(len(conversations))
        return [self(c) for c in conversations]


def code(text):
    return f"```python\n{text}\n```"


# ---------- new checks ----------

def test_join_without_matches(sandbox):
    wrong = "print(len(orders.merge(customers, left_on='order_id', right_on='customer_id', how='left')))"
    assert "No matches" in sandbox.run(wrong)
    assert "No matches" not in sandbox.run("print(len(orders.merge(customers, on='customer_id')))")


@pytest.mark.parametrize("wrong", [
    "orders[customers['state'] == 'SP']",
    "orders[(orders['order_purchase_timestamp'].dt.year == 2017) & (customers['state'] == 'SP')]",
    "orders.loc[customers['state'].isin(['SP']), 'order_id']",
])
def test_filter_with_another_table(sandbox, wrong):
    assert "Row order: 'orders' is filtered with a condition on 'customers'" in sandbox.run(f"print(len({wrong}))")


@pytest.mark.parametrize("right", [
    "orders[orders['customer_id'].isin(customers['customer_id'])]",
    "orders[orders['order_id'] > 3]",
    "orders[~(orders['order_id'] > 3) | (orders['order_id'] == 5)]",
    "orders[['order_id', 'customer_id']]",
])
def test_normal_filters_give_no_warning(sandbox, right):
    assert "CHECK" not in sandbox.run(f"print(len({right}))")


def test_useless_group(sandbox):
    assert "Useless group" in sandbox.run("print(orders.groupby('customer_id').size().mean())")
    assert "Useless group" in sandbox.run("print(orders['customer_id'].value_counts().mean())")
    assert "CHECK" not in sandbox.run("print(customers.groupby('state').size().mean())")


def test_version_1_does_not_have_the_new_checks():
    old = Sandbox({"orders": ORDERS, "customers": CUSTOMERS}, checks=True)
    assert "CHECK" not in old.run("print(orders.groupby('customer_id').size().mean())")


# ---------- definitions ----------

def test_new_definitions_only_in_version_2(monkeypatch):
    monkeypatch.setattr("harness.prompt.LINKS", [])
    old = build_instructions({"orders": ORDERS}, definitions=True)
    new = build_instructions({"orders": ORDERS}, definitions=True, version=2)
    assert "always follow them" in old and "amount paid" not in old
    assert "only if the question uses that word" in new and "amount paid" in new


# ---------- final review ----------

def test_review_can_correct_the_answer(sandbox):
    model = PretendModel({"How many?": [code("print(19)"), "ANSWER: 19", code("print(len(orders))"), "ANSWER: 20"]})
    log = run_agent("How many?", model, sandbox, "", review=True)
    assert (log["answer_before_review"], log["answer"]) == ("19", "20")


def test_answer_is_kept_when_the_steps_run_out_during_the_review(sandbox):
    model = PretendModel({"How many?": ["ANSWER: 20", "Hmm."]})
    assert run_agent("How many?", model, sandbox, "", max_steps=2, review=True)["answer"] == "20"


def test_thoughts_are_saved_but_not_sent_back(sandbox):
    log = run_agent("How many?", PretendModel({"How many?": ["ANSWER: 20"]}), sandbox, "")
    assert log["thoughts"] == ["my thoughts"]
    assert not any("my thoughts" in m["content"] for m in log["messages"])


# ---------- many questions at the same time ----------

def test_many_questions_together_and_continue(sandbox, tmp_path):
    questions = [Question(1, "none", "One?", None), Question(2, "none", "Two?", None), Question(3, "none", "Three?", None)]
    model = PretendModel({"One?": ["ANSWER: 1"], "Two?": [code("print(2)"), "ANSWER: 2"]})
    run_exam_together("v", questions[:2], model, sandbox, "", tmp_path)
    assert model.batches == [2, 1]  # the second round has only one question left
    model = PretendModel({"Three?": ["ANSWER: 3"]})  # the first two must not be asked again
    logs = run_exam_together("v", questions, model, sandbox, "", tmp_path)
    assert {k: log["answer"] for k, log in logs.items()} == {1: "1", 2: "2", 3: "3"}


def test_warnings_are_counted_per_question(sandbox, tmp_path):
    wrong = code("print(orders.groupby('customer_id').size().mean())")
    questions = [Question(i, "none", f"{i}?", None) for i in (1, 2)]
    model = PretendModel({q.text: [wrong, wrong, wrong, "ANSWER: 1"] for q in questions})
    logs = run_exam_together("v", questions, model, sandbox, "", tmp_path)
    for log in logs.values():
        assert sum("Useless group" in m["content"] for m in log["messages"]) == 2


# ---------- last step and several runs ----------

def test_model_is_told_when_one_reply_is_left(sandbox):
    model = PretendModel({"How many?": [code("print(1)"), code("print(20)"), "ANSWER: 20"]})
    log = run_agent("How many?", model, sandbox, "", max_steps=3, announce_end=True)
    told = ["one reply left" in m["content"] for m in log["messages"]]
    assert told == [False, False, False, False, False, True, False]
    assert log["answer"] == "20"


def test_difference_between_versions():
    def rows(version, right, run):
        return [{"version": version, "run": run, "id": i, "result": "correct" if i < right else "wrong"} for i in range(40)]

    results = pd.DataFrame(rows("old", 10, 1) + rows("new", 30, 1) + rows("old", 10, 2) + rows("new", 32, 2))
    assert score_per_run(results).loc["new"].tolist() == [30, 32, 31]
    average, low, high = difference(results, "old", "new")
    assert average == 21 and 0 < low < 21 < high
    assert difference(results, "old", "old") == (0, 0, 0)


def test_basic_version_has_no_help(monkeypatch):
    monkeypatch.setattr("harness.prompt.LINKS", [])
    model = PretendModel({})
    tables = {"orders": ORDERS, "customers": CUSTOMERS}
    basic = set_up("basic", model, tables, seed=1)
    assert "BUSINESS DEFINITIONS" not in basic["instructions"]
    assert "CHECK" not in basic["sandbox"].run("print(orders.groupby('customer_id').size().mean())")
    assert not basic["review"] and not basic["announce_end"] and not model.thinking
    assert "BUSINESS DEFINITIONS" in set_up("v1", model, tables)["instructions"]
