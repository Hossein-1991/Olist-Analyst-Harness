"""Small made-up tables with known answers, so no download is needed."""
import pandas as pd
import pytest

from harness.data import check_links, load_tables


@pytest.fixture
def tables():
    return {
        "orders": pd.DataFrame({"order_id": ["a", "b"], "customer_id": [1, 2]}),
        "customers": pd.DataFrame({"customer_id": [1, 2]}),
        "items": pd.DataFrame(
            {"order_id": ["a", "a", "z"], "product_id": [7, 7, 8], "seller_id": [5, 5, 5]}
        ),
        "payments": pd.DataFrame({"order_id": ["a", "b"]}),
        "reviews": pd.DataFrame({"order_id": ["a", "b"]}),
        "products": pd.DataFrame({"product_id": [7, 8], "product_category_name": ["x", None]}),
        "sellers": pd.DataFrame({"seller_id": [5]}),
        "categories": pd.DataFrame({"product_category_name": ["x"]}),
    }


def test_finds_repeats_and_missing_matches(tables):
    row = check_links(tables).set_index("link").loc["items -> orders"]
    assert row["target_unique"]
    assert row["max_rows_per_key"] == 2    # order "a" has two items
    assert row["rows_without_match"] == 1  # order "z" does not exist


def test_finds_key_that_is_not_unique(tables):
    tables["sellers"] = pd.DataFrame({"seller_id": [5, 5]})
    row = check_links(tables).set_index("link").loc["items -> sellers"]
    assert not row["target_unique"]


def test_empty_category_is_not_a_missing_match(tables):
    row = check_links(tables).set_index("link").loc["products -> categories"]
    assert row["rows_without_match"] == 0


def test_load_tables_names_the_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="olist_orders_dataset.csv"):
        load_tables(tmp_path)
