"""Load the Olist tables and describe how they connect.

The harness uses this file twice:
  1. to give the model's code the tables it may work with;
  2. to tell the model (and later our checks) how the tables are linked.
"""
from pathlib import Path

import pandas as pd

KAGGLE_NAME = "olistbr/brazilian-ecommerce"

# short name -> file name. We skip the geolocation table: it is the biggest
# file and our questions only need the state, which customers already has.
FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "categories": "product_category_name_translation.csv",
}

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}

# (table, column, table it points to). The column should be unique in the
# table it points to, so following a link never multiplies rows.
LINKS = [
    ("orders", "customer_id", "customers"),
    ("items", "order_id", "orders"),
    ("payments", "order_id", "orders"),
    ("reviews", "order_id", "orders"),
    ("items", "product_id", "products"),
    ("items", "seller_id", "sellers"),
    ("products", "product_category_name", "categories"),
]


def download():
    """Download the dataset from Kaggle and return the folder it is in."""
    import kagglehub  # imported here so the rest works without it

    return Path(kagglehub.dataset_download(KAGGLE_NAME))


def load_tables(folder):
    """Read the CSV files in `folder` into a dict of DataFrames."""
    folder = Path(folder)
    missing = [f for f in FILES.values() if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"Not found in {folder}: {missing}")

    tables = {}
    for name, file in FILES.items():
        # utf-8-sig removes an invisible mark at the start of one of the files
        tables[name] = pd.read_csv(
            folder / file,
            encoding="utf-8-sig",
            parse_dates=DATE_COLUMNS.get(name, []),
        )
    return tables


def check_links(tables):
    """Test every link in LINKS against the real data.

    target_unique      is the key unique in the table it points to?
    rows_without_match rows whose key is filled in but not found there
    max_rows_per_key   the most rows sharing one key (above 1 = "many")
    """
    rows = []
    for table, column, target in LINKS:
        keys = tables[table][column].dropna()
        target_keys = tables[target][column]
        rows.append(
            {
                "link": f"{table} -> {target}",
                "column": column,
                "target_unique": target_keys.is_unique,
                "rows_without_match": int((~keys.isin(target_keys)).sum()),
                "max_rows_per_key": int(keys.value_counts().max()),
            }
        )
    return pd.DataFrame(rows)
