"""The final exam: 20 new questions.

The practice exam (questions.py) was used to find mistakes and to design the
checks. These questions were written afterwards, before any model saw them, and
the harness is not changed after this exam. So this is the fair test.

Same structure and the same mix of traps as the practice exam.
"""
from exam.questions import (
    FIRST_MONTH, LAST_MONTH, Question, delivered_items, items_with_category,
    month, orders_in_category, year,
)


def category_products(t):
    return t["products"].merge(t["categories"], on="product_category_name", how="left")


# ---------- no trap ----------

def shipped_orders(t):
    return (t["orders"]["order_status"] == "shipped").sum()


def highest_price(t):
    return t["items"]["price"].max()


def second_seller_state(t):
    return t["sellers"]["seller_state"].value_counts().index[1]


def five_star_percent(t):
    return (t["reviews"]["review_score"] == 5).mean() * 100


def average_installments(t):
    p = t["payments"]
    return p.loc[p["payment_type"] == "credit_card", "payment_installments"].mean()


def toy_products(t):
    return (category_products(t)["product_category_name_english"] == "toys").sum()


# ---------- definition ----------

def in_first_quarter_2018(rows):
    return month(rows).isin(["2018-01", "2018-02", "2018-03"])


def revenue_quarter(t):
    items = delivered_items(t)
    return items.loc[in_first_quarter_2018(items), "price"].sum()


def revenue_quarter_mistake(t):  # includes orders that were not delivered
    items = t["items"].merge(t["orders"], on="order_id")
    return items.loc[in_first_quarter_2018(items), "price"].sum()


def revenue_mg(t):
    items = delivered_items(t).merge(t["customers"], on="customer_id")
    return items.loc[(year(items) == 2017) & (items["customer_state"] == "MG"), "price"].sum()


def revenue_mg_mistake(t):  # includes orders that were not delivered
    items = t["items"].merge(t["orders"], on="order_id").merge(t["customers"], on="customer_id")
    return items.loc[(year(items) == 2017) & (items["customer_state"] == "MG"), "price"].sum()


def customers_2018(t, column="customer_unique_id"):
    o = t["orders"].merge(t["customers"], on="customer_id")
    return o.loc[year(o) == 2018, column].nunique()


def customers_2018_mistake(t):
    return customers_2018(t, "customer_id")


def orders_per_customer(t):
    return len(t["orders"]) / t["customers"]["customer_unique_id"].nunique()


def orders_per_customer_mistake(t):
    return len(t["orders"]) / t["customers"]["customer_id"].nunique()


# ---------- double counting ----------

def paid_several_items(t):
    items_per_order = t["items"].groupby("order_id").size()
    ids = items_per_order[items_per_order > 1].index
    return t["payments"].loc[t["payments"]["order_id"].isin(ids), "payment_value"].sum()


def paid_several_items_mistake(t):
    items = t["items"]
    several = items[items.groupby("order_id")["order_item_id"].transform("size") > 1]
    return several.merge(t["payments"], on="order_id")["payment_value"].sum()


def average_order_price(t):
    return t["items"].groupby("order_id")["price"].sum().mean()


def average_order_price_mistake(t):  # average per item, not per order
    return t["items"]["price"].mean()


def boleto_watches(t):
    p = t["payments"]
    boleto = p[p["payment_type"] == "boleto"]
    return boleto.loc[boleto["order_id"].isin(orders_in_category(t, "watches_gifts")), "payment_value"].sum()


def boleto_watches_mistake(t):
    p = t["payments"]
    ids = orders_in_category(t, "watches_gifts").to_frame()
    return ids.merge(p[p["payment_type"] == "boleto"], on="order_id")["payment_value"].sum()


def one_star_computer_rows(t):
    r = t["reviews"]
    ids = orders_in_category(t, "computers_accessories").to_frame()
    return ids.merge(r[r["review_score"] == 1], on="order_id")["order_id"]


def one_star_computers(t):
    return one_star_computer_rows(t).nunique()


def one_star_computers_mistake(t):  # counts items, not orders
    return len(one_star_computer_rows(t))


def paid_rj_sellers(t):
    s = t["sellers"]
    ids = t["items"].loc[t["items"]["seller_id"].isin(s.loc[s["seller_state"] == "RJ", "seller_id"]), "order_id"]
    paid = t["payments"][t["payments"]["order_id"].isin(ids)]
    return paid.groupby("order_id")["payment_value"].sum().mean()


def paid_rj_sellers_mistake(t):  # average over joined rows
    items = t["items"].merge(t["sellers"], on="seller_id")
    return items[items["seller_state"] == "RJ"].merge(t["payments"], on="order_id")["payment_value"].mean()


# ---------- incomplete months ----------

def fewest_orders_month(t):
    return month(t["orders"]).value_counts().sort_index().loc[FIRST_MONTH:LAST_MONTH].idxmin()


def fewest_orders_month_mistake(t):
    return month(t["orders"]).value_counts().idxmin()


def monthly_revenue(t):
    items = delivered_items(t)
    return items.groupby(month(items))["price"].sum()


def average_monthly_revenue(t):
    return monthly_revenue(t).loc[FIRST_MONTH:LAST_MONTH].mean()


def average_monthly_revenue_mistake(t):
    return monthly_revenue(t).mean()


def orders_per_month_2018(t):
    return month(t["orders"]).value_counts().sort_index().loc["2018-01":LAST_MONTH].mean()


def orders_per_month_2018_mistake(t):
    return month(t["orders"]).value_counts().sort_index().loc["2018-01":].mean()


# ---------- lost rows ----------

def bed_bath_order_share(t):
    return orders_in_category(t, "bed_bath_table").nunique() / len(t["orders"]) * 100


def bed_bath_order_share_mistake(t):  # leaves out orders without items or category
    items = items_with_category(t).dropna(subset=["product_category_name_english"])
    return orders_in_category(t, "bed_bath_table").nunique() / items["order_id"].nunique() * 100


def sports_product_share(t):
    return (category_products(t)["product_category_name_english"] == "sports_leisure").mean() * 100


def sports_product_share_mistake(t):  # leaves out products without a category
    return category_products(t)["product_category_name_english"].value_counts(normalize=True)["sports_leisure"] * 100


FINAL_QUESTIONS = [
    Question(21, "none", "How many orders have the status 'shipped'?", shipped_orders),
    Question(22, "none", "What is the highest price of a single row in the items table?", highest_price),
    Question(23, "none", "Which seller_state has the second most sellers? Give the two-letter code.", second_seller_state),
    Question(24, "none", "What percentage of all rows in the reviews table have a review_score of 5?", five_star_percent),
    Question(25, "none", "What is the average value of payment_installments over all rows of the payments table with payment_type 'credit_card'?", average_installments),
    Question(26, "none", "How many products belong to the category toys (English name)?", toy_products),
    Question(27, "definition", "What was our revenue in the first quarter of 2018 (January to March)?", revenue_quarter, revenue_quarter_mistake),
    Question(28, "definition", "What was our revenue in 2017 from customers in the state MG?", revenue_mg, revenue_mg_mistake),
    Question(29, "definition", "How many different customers placed an order in 2018?", customers_2018, customers_2018_mistake),
    Question(30, "definition", "How many orders has a customer placed on average?", orders_per_customer, orders_per_customer_mistake),
    Question(31, "double counting", "Take all orders that contain more than one item. What is the total amount paid for these orders?", paid_several_items, paid_several_items_mistake),
    Question(32, "double counting", "What is the average total item price per order (without freight), over all orders that contain at least one item?", average_order_price, average_order_price_mistake),
    Question(33, "double counting", "Take all orders that contain at least one item from the category watches_gifts (English name). What is the total amount paid by boleto for these orders?", boleto_watches, boleto_watches_mistake),
    Question(34, "double counting", "How many orders contain at least one item from the category computers_accessories (English name) and received a review with score 1?", one_star_computers, one_star_computers_mistake),
    Question(35, "double counting", "Take all orders that contain at least one item from a seller in the state RJ. What is the average total amount paid per order?", paid_rj_sellers, paid_rj_sellers_mistake),
    Question(36, "incomplete months", "In which month did we receive the fewest orders? Answer as YYYY-MM.", fewest_orders_month, fewest_orders_month_mistake),
    Question(37, "incomplete months", "What is our average revenue per month?", average_monthly_revenue, average_monthly_revenue_mistake),
    Question(38, "incomplete months", "What was the average number of orders per month in 2018?", orders_per_month_2018, orders_per_month_2018_mistake),
    Question(39, "lost rows", "What percentage of all orders contain at least one item from the category bed_bath_table (English name)?", bed_bath_order_share, bed_bath_order_share_mistake),
    Question(40, "lost rows", "What percentage of all products belong to the category sports_leisure (English name)?", sports_product_share, sports_product_share_mistake),
]
