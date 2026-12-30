"""Automatic checks that watch the model's code while it runs.

`install` replaces a few pandas functions with versions that do the same work
and also look for three common mistakes:
  1. double counting    a join repeats rows on both sides
  2. lost rows          a join drops rows, although nothing was filtered
  3. incomplete months  a calculation per month includes nearly empty months

The checks don't know the questions or the answers. They can miss mistakes and
they can warn when nothing is wrong, so they only inform the model.

This file is copied into the sandbox, so it must not import our other files.
"""
import pandas as pd

DATE_TABLE, DATE_COLUMN = "orders", "order_purchase_timestamp"
NEARLY_EMPTY = 0.10  # less than 10% of the orders of a typical month

notes = []


def add(note):
    if note not in notes:
        notes.append(note)


# ---------- check 1 ----------

def check_double_counting(left, right, left_key, right_key):
    repeated_left = left.loc[left[left_key].duplicated(), left_key]
    repeated_right = right.loc[right[right_key].duplicated(), right_key]
    both = set(repeated_left.dropna()) & set(repeated_right.dropna())
    if both:
        add(
            f"Double counting: in a join on '{left_key}', {len(both):,} keys have several rows in BOTH "
            "tables, so their rows were multiplied. Sums and averages over the result can be wrong. "
            "Filter with isin(), or aggregate one table to one row per key before joining."
        )


# ---------- check 2 ----------

def check_lost_rows(left, right, left_key, right_key, how, all_keys):
    if how not in ("inner", "right"):
        return  # a left or outer join keeps the rows
    # If the right table was filtered, dropping rows is probably the purpose
    if right[right_key].nunique() not in all_keys.get(right_key, []):
        return
    lost = int((~left[left_key].isin(right[right_key].dropna())).sum())
    if lost:
        add(
            f"Lost rows: a join on '{left_key}' dropped {lost:,} of {len(left):,} rows that have no match. "
            "This matters for averages, percentages and counts. Use how='left' to keep them."
        )


# ---------- check 3 ----------

def nearly_empty_months(dates):
    """Months with far fewer rows than a typical month, such as the start or end of the data."""
    counts = dates.dropna().dt.strftime("%Y-%m").value_counts()
    return set(counts[counts < NEARLY_EMPTY * counts.median()].index)


def months_used(keys):
    """Return the months in the grouping keys as 'YYYY-MM', or an empty set."""
    for key in keys:
        text = key.dropna().astype(str)
        if len(text) and text.str.fullmatch(r"\d{4}-\d{2}").all():
            return set(text)
    if len(keys) == 2:  # grouped by year and month as two numbers
        year, month = keys
        if year.between(1900, 2100).all() and month.between(1, 12).all():
            return set(year.astype(int).astype(str) + "-" + month.astype(int).astype(str).str.zfill(2))
    return set()


def check_months(keys, empty_months):
    found = sorted(months_used(keys) & empty_months)
    if found:
        add(
            f"Incomplete months: the calculation per month includes {', '.join(found)}, which have almost no "
            "orders. The data is probably incomplete there. Leave them out of averages and comparisons."
        )


# ---------- connect the checks to pandas ----------

def quietly(check, *args):
    """A bug in a check must never break the model's code."""
    try:
        check(*args)
    except Exception:
        pass


def install(tables):
    # How many different values each column has in the complete tables
    all_keys = {}
    for table in tables.values():
        for column in table.columns:
            all_keys.setdefault(column, set()).add(table[column].nunique())
    empty_months = nearly_empty_months(tables[DATE_TABLE][DATE_COLUMN]) if DATE_TABLE in tables else set()

    original_merge = pd.DataFrame.merge
    original_groupby = {c: c.groupby for c in (pd.DataFrame, pd.Series)}
    original_counts = pd.Series.value_counts

    def check_join(left, right, how, on, left_on, right_on):
        left_key, right_key = left_on or on, right_on or on
        if isinstance(left_key, list) and len(left_key) == 1:
            left_key, right_key = left_key[0], right_key[0]
        if left_key is None:
            left_key = right_key = [c for c in left.columns if c in right.columns][0]
        if isinstance(left_key, str):  # joins on several columns are not checked
            quietly(check_double_counting, left, right, left_key, right_key)
            quietly(check_lost_rows, left, right, left_key, right_key, how, all_keys)

    def merge(self, right, how="inner", on=None, left_on=None, right_on=None, *args, **kwargs):
        result = original_merge(self, right, how, on, left_on, right_on, *args, **kwargs)
        quietly(check_join, self, right, how, on, left_on, right_on)
        return result

    def make_groupby(kind):
        def groupby(self, by=None, *args, **kwargs):
            def check():
                keys = by if isinstance(by, list) else [by]
                check_months([self[k] if isinstance(k, str) else k for k in keys], empty_months)
            quietly(check)
            return original_groupby[kind](self, by, *args, **kwargs)
        return groupby

    def value_counts(self, *args, **kwargs):
        quietly(check_months, [self], empty_months)
        return original_counts(self, *args, **kwargs)

    pd.DataFrame.merge = merge
    pd.merge = lambda left, right, *args, **kwargs: merge(left, right, *args, **kwargs)
    for kind in original_groupby:
        kind.groupby = make_groupby(kind)
    pd.Series.value_counts = value_counts
