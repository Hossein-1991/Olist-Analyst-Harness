"""Three more checks, added in version 2 after reading the first final exam.

  4. no matches     a join finds no common values, so the columns don't fit
  5. row order      a table is filtered with a condition on another table
  6. useless group  every group has one row, so the key may be the wrong one

Like checks.py, this file is copied into the sandbox and only informs the model.
"""
import ast

import pandas as pd
from checks import add, quietly


# ---------- check 4 ----------

def check_no_matches(left, right, left_key, right_key):
    if len(left) and len(right) and not left[left_key].isin(right[right_key].dropna()).any():
        add(
            f"No matches: a join of '{left_key}' with '{right_key}' found no common values at all. "
            "These columns probably don't contain the same kind of data. See HOW THE TABLES CONNECT."
        )


# ---------- check 5 ----------

def tables_in_condition(node, tables):
    """Which tables does a condition such as orders['x'] == 1 belong to?"""
    if isinstance(node, ast.BinOp):  # condition & condition
        return tables_in_condition(node.left, tables) | tables_in_condition(node.right, tables)
    if isinstance(node, ast.UnaryOp):  # ~condition
        return tables_in_condition(node.operand, tables)
    if isinstance(node, ast.Compare):
        return tables_in_condition(node.left, tables)
    while isinstance(node, (ast.Call, ast.Attribute, ast.Subscript)):  # orders['x'].dt.year
        node = node.func if isinstance(node, ast.Call) else node.value
    return {node.id} & tables if isinstance(node, ast.Name) else set()


def check_filters(code, tables):
    """Look at the text of the code, because the mistake leaves no trace in the data."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        target, condition = node.value, node.slice
        if isinstance(target, ast.Attribute) and target.attr == "loc":  # orders.loc[condition, 'x']
            target = target.value
            condition = condition.elts[0] if isinstance(condition, ast.Tuple) else condition
        if not isinstance(condition, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call)):
            continue
        used = tables_in_condition(condition, tables)
        if isinstance(target, ast.Name) and target.id in tables and used - {target.id}:
            other = sorted(used - {target.id})[0]
            add(
                f"Row order: '{target.id}' is filtered with a condition on '{other}'. The rows of these "
                "tables are not in the same order, so this selects the wrong rows. Join them first."
            )


# ---------- check 6 ----------

def check_useless_group(key, name):
    if len(key) > 10 and key.notna().any() and not key.duplicated().any():
        add(
            f"Useless group: every value of '{name}' appears only once, so each group has exactly one row. "
            "Check if this column really identifies what you want to count."
        )


# ---------- connect the checks to pandas ----------

def install():
    # These functions may already contain the checks from checks.py
    earlier_merge = pd.DataFrame.merge
    earlier_groupby = {c: c.groupby for c in (pd.DataFrame, pd.Series)}
    earlier_counts = pd.Series.value_counts

    def check_join(left, right, on, left_on, right_on):
        left_key, right_key = left_on or on, right_on or on
        if isinstance(left_key, list) and len(left_key) == 1:
            left_key, right_key = left_key[0], right_key[0]
        if isinstance(left_key, str) and isinstance(right_key, str):
            check_no_matches(left, right, left_key, right_key)

    def merge(self, right, how="inner", on=None, left_on=None, right_on=None, *args, **kwargs):
        result = earlier_merge(self, right, how, on, left_on, right_on, *args, **kwargs)
        quietly(check_join, self, right, on, left_on, right_on)
        return result

    def make_groupby(kind):
        def groupby(self, by=None, *args, **kwargs):
            def check():
                key = by[0] if isinstance(by, list) and len(by) == 1 else by
                if isinstance(key, str):
                    check_useless_group(self[key], key)
            quietly(check)
            return earlier_groupby[kind](self, by, *args, **kwargs)
        return groupby

    def value_counts(self, *args, **kwargs):
        quietly(check_useless_group, self, self.name)
        return earlier_counts(self, *args, **kwargs)

    pd.DataFrame.merge = merge
    pd.merge = lambda left, right, *args, **kwargs: merge(left, right, *args, **kwargs)
    for kind in earlier_groupby:
        kind.groupby = make_groupby(kind)
    pd.Series.value_counts = value_counts
