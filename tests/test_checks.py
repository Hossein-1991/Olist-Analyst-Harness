"""Test the checks through the sandbox, on small made-up tables."""
import pandas as pd
import pytest

from harness.definitions import DEFINITIONS
from harness.prompt import build_instructions
from harness.sandbox import Sandbox

MONTHS = ["2017-01"] * 30 + ["2017-02"] * 30 + ["2017-03"] * 30 + ["2017-04"]  # April is nearly empty
ORDERS = pd.DataFrame({
    "order_id": range(91),
    "order_purchase_timestamp": pd.to_datetime([m + "-15" for m in MONTHS]),
})
ITEMS = pd.DataFrame({"order_id": [0, 0, 1], "price": [10, 20, 30]})
PAYMENTS = pd.DataFrame({"order_id": [0, 0, 1], "paid": [15, 15, 30]})


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox({"orders": ORDERS, "items": ITEMS, "payments": PAYMENTS}, checks=True)


@pytest.fixture(autouse=True)
def start_new_question(sandbox):
    sandbox.new_question()


@pytest.mark.parametrize("code", [
    "print(items.merge(payments, on='order_id')['paid'].sum())",
    "print(items.merge(payments)['paid'].sum())",
    "print(pd.merge(items, payments, on=['order_id'])['paid'].sum())",
    "print(items.merge(payments, left_on='order_id', right_on='order_id')['paid'].sum())",
])
def test_double_counting_is_found(sandbox, code):
    result = sandbox.run(code)
    assert result.startswith("90\n")  # the real sum is 60, and the code still works
    assert "Double counting" in result


def test_safe_join_gives_no_warning(sandbox):
    code = "p = payments.groupby('order_id', as_index=False)['paid'].sum()\nprint(len(items.merge(p, on='order_id')))"
    assert sandbox.run(code) == "3"


def test_lost_rows_are_found(sandbox):
    result = sandbox.run("print(len(orders.merge(items, on='order_id')))")
    assert "dropped 89 of 91 rows" in result


def test_left_join_gives_no_warning(sandbox):
    assert sandbox.run("print(len(orders.merge(items, on='order_id', how='left')))") == "92"


def test_filtered_table_gives_no_lost_rows_warning(sandbox):
    assert sandbox.run("print(len(orders.merge(items[items['price'] > 25], on='order_id')))") == "1"


@pytest.mark.parametrize("month", [
    "orders['m'] = d.dt.to_period('M')\nprint(orders.groupby('m').size().mean())",
    "print(orders.groupby(d.dt.strftime('%Y-%m')).size().mean())",
    "print(d.dt.to_period('M').value_counts().mean())",
    "print(orders.groupby([d.dt.year, d.dt.month]).size().mean())",
])
def test_incomplete_month_is_found(sandbox, month):
    result = sandbox.run("d = orders['order_purchase_timestamp']\n" + month)
    assert result.startswith("22.75") and "2017-04" in result


def test_complete_months_give_no_warning(sandbox):
    code = "o = orders[orders['order_purchase_timestamp'] < '2017-04-01']\nprint(o.groupby(o['order_purchase_timestamp'].dt.to_period('M')).size().mean())"
    assert sandbox.run(code) == "30.0"


def test_notes_do_not_stay_for_the_next_run(sandbox):
    sandbox.run("print(len(items.merge(payments, on='order_id')))")
    assert sandbox.run("print(1)") == "1"


def test_each_check_warns_at_most_twice_per_question(sandbox):
    double = "print(len(items.merge(payments, on='order_id')))"
    sandbox.new_question()
    assert ["Double counting" in sandbox.run(double) for _ in range(3)] == [True, True, False]
    # another type of check can still warn, and a new question starts again
    assert "Lost rows" in sandbox.run("print(len(orders.merge(items, on='order_id')))")
    sandbox.new_question()
    assert "Double counting" in sandbox.run(double)


def test_checks_are_off_by_default():
    basic = Sandbox({"items": ITEMS, "payments": PAYMENTS})
    assert basic.run("print(items.merge(payments, on='order_id')['paid'].sum())") == "90"


def test_definitions_are_only_shown_when_asked(monkeypatch):
    monkeypatch.setattr("harness.prompt.LINKS", [])
    tables = {"items": ITEMS}
    assert DEFINITIONS["revenue"] not in build_instructions(tables)
    assert DEFINITIONS["revenue"] in build_instructions(tables, definitions=True)
