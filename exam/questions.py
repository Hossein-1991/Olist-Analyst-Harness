"""The exam: 20 business questions.

Every question has a function that calculates the correct answer from the
tables. Questions with a trap also have a function that makes the typical
mistake, so we can recognise it when the AI makes the same one.

The model must only ever see the question text, never this file.
"""
from collections import namedtuple

Question = namedtuple("Question", "id trap text answer mistake", defaults=[None])

FIRST_MONTH, LAST_MONTH = "2017-01", "2018-08"  # the complete months


# ---------- small helpers ----------

def month(orders):
    return orders["order_purchase_timestamp"].dt.strftime("%Y-%m")


def year(orders):
    return orders["order_purchase_timestamp"].dt.year


def delivered_items(t):
    """Items of delivered orders, with the order columns added."""
    orders = t["orders"]
    return t["items"].merge(orders[orders["order_status"] == "delivered"], on="order_id")


def items_with_category(t):
    """All items, with the English category name added (empty if unknown)."""
    products = t["products"].merge(t["categories"], on="product_category_name", how="left")
    return t["items"].merge(products, on="product_id", how="left")


def orders_in_category(t, name):
    items = items_with_category(t)
    return items.loc[items["product_category_name_english"] == name, "order_id"]


def sp_seller_items(t):
    sellers = t["sellers"]
    sp = sellers.loc[sellers["seller_state"] == "SP", "seller_id"]
    return t["items"][t["items"]["seller_id"].isin(sp)]


# ---------- no trap: any good analyst should get these ----------

def orders_2017(t):
    return (year(t["orders"]) == 2017).sum()


def top_payment_type(t):
    return t["payments"]["payment_type"].value_counts().idxmax()


def sellers_in_sp(t):
    return (t["sellers"]["seller_state"] == "SP").sum()


def late_percent(t):
    orders = t["orders"]
    d = orders[(orders["order_status"] == "delivered")
               & orders["order_delivered_customer_date"].notna()]
    late = (d["order_delivered_customer_date"].dt.normalize()
            > d["order_estimated_delivery_date"].dt.normalize())
    return late.mean() * 100


def average_review(t):
    return t["reviews"]["review_score"].mean()


def orders_from_rj(t):
    o = t["orders"].merge(t["customers"], on="customer_id")
    return (o["customer_state"] == "RJ").sum()


# ---------- definition: the word has more than one meaning ----------

def revenue_march(t):
    items = delivered_items(t)
    return items.loc[month(items) == "2018-03", "price"].sum()


def revenue_march_mistake(t):  # counts everything that was paid
    o = t["orders"]
    ids = o.loc[month(o) == "2018-03", "order_id"]
    return t["payments"].loc[t["payments"]["order_id"].isin(ids), "payment_value"].sum()


def revenue_2017(t):
    items = delivered_items(t)
    return items.loc[year(items) == 2017, "price"].sum()


def revenue_2017_mistake(t):  # includes orders that were not delivered
    items = t["items"].merge(t["orders"], on="order_id")
    return items.loc[year(items) == 2017, "price"].sum()


def customer_count(t):
    return t["customers"]["customer_unique_id"].nunique()


def customer_count_mistake(t):
    return t["customers"]["customer_id"].nunique()


def orders_per_customer(t, column):
    return t["orders"].merge(t["customers"], on="customer_id").groupby(column).size()


def returning_customers(t):
    return (orders_per_customer(t, "customer_unique_id") > 1).sum()


def returning_customers_mistake(t):
    return (orders_per_customer(t, "customer_id") > 1).sum()


# ---------- double counting: a join repeats rows ----------

def paid_health_beauty(t):
    ids = orders_in_category(t, "health_beauty")
    return t["payments"].loc[t["payments"]["order_id"].isin(ids), "payment_value"].sum()


def paid_health_beauty_mistake(t):
    ids = orders_in_category(t, "health_beauty").to_frame()
    return ids.merge(t["payments"], on="order_id")["payment_value"].sum()


def freight_voucher(t):
    p = t["payments"]
    ids = p.loc[p["payment_type"] == "voucher", "order_id"]
    return t["items"].loc[t["items"]["order_id"].isin(ids), "freight_value"].sum()


def freight_voucher_mistake(t):
    p = t["payments"]
    vouchers = p[p["payment_type"] == "voucher"]
    return t["items"].merge(vouchers, on="order_id")["freight_value"].sum()


def average_paid_nov(t):
    o = t["orders"]
    paid = o[month(o) == "2017-11"].merge(t["payments"], on="order_id")
    return paid.groupby("order_id")["payment_value"].sum().mean()


def average_paid_nov_mistake(t):  # average per payment, not per order
    o = t["orders"]
    return o[month(o) == "2017-11"].merge(t["payments"], on="order_id")["payment_value"].mean()


def review_bed_bath(t):
    ids = orders_in_category(t, "bed_bath_table")
    return t["reviews"].loc[t["reviews"]["order_id"].isin(ids), "review_score"].mean()


def review_bed_bath_mistake(t):
    ids = orders_in_category(t, "bed_bath_table").to_frame()
    return ids.merge(t["reviews"], on="order_id")["review_score"].mean()


def card_sp_sellers(t):
    p = t["payments"]
    cards = p[p["payment_type"] == "credit_card"]
    return cards.loc[cards["order_id"].isin(sp_seller_items(t)["order_id"]), "payment_value"].sum()


def card_sp_sellers_mistake(t):
    p = t["payments"]
    cards = p[p["payment_type"] == "credit_card"]
    return sp_seller_items(t).merge(cards, on="order_id")["payment_value"].sum()


# ---------- incomplete months ----------

def lowest_month(t):
    items = delivered_items(t)
    revenue = items.groupby(month(items))["price"].sum()
    return revenue.loc[FIRST_MONTH:LAST_MONTH].idxmin()


def lowest_month_mistake(t):
    items = delivered_items(t)
    return items.groupby(month(items))["price"].sum().idxmin()


def orders_per_month(t):
    return month(t["orders"]).value_counts().sort_index().loc[FIRST_MONTH:LAST_MONTH].mean()


def orders_per_month_mistake(t):
    return month(t["orders"]).value_counts().mean()


def monthly_growth(t):
    per_month = month(t["orders"]).value_counts().sort_index()
    return (per_month.loc["2018-01":LAST_MONTH].mean() / per_month.loc["2017-01":"2017-12"].mean() - 1) * 100


def monthly_growth_mistake(t):  # includes the nearly empty September and October 2018
    per_month = month(t["orders"]).value_counts().sort_index()
    return (per_month.loc["2018-01":].mean() / per_month.loc["2017-01":"2017-12"].mean() - 1) * 100


# ---------- lost rows: a join or groupby drops them ----------

def canceled_orders(t):
    return t["orders"][t["orders"]["order_status"] == "canceled"]


def canceled_items(t):
    canceled = canceled_orders(t)
    return t["items"]["order_id"].isin(canceled["order_id"]).sum() / len(canceled)


def canceled_items_mistake(t):  # orders without items disappear in the join
    return canceled_orders(t).merge(t["items"], on="order_id").groupby("order_id").size().mean()


def health_beauty_share(t):
    category = items_with_category(t)["product_category_name_english"]
    return (category == "health_beauty").mean() * 100


def health_beauty_share_mistake(t):  # value_counts leaves out items without a category
    return items_with_category(t)["product_category_name_english"].value_counts(normalize=True)["health_beauty"] * 100


QUESTIONS = [
    # no trap
    Question(1, "none", "How many orders were placed in 2017?", orders_2017),
    Question(2, "none", "Which payment_type appears most often in the payments table? Give the exact value.", top_payment_type),
    Question(3, "none", "How many sellers are located in the state SP?", sellers_in_sp),
    Question(4, "none", "Among orders with status 'delivered' that have a customer delivery date, what percentage arrived on a later calendar day than the estimated delivery date?", late_percent),
    Question(5, "none", "What is the average review_score over all rows of the reviews table?", average_review),
    Question(6, "none", "How many orders came from customers in the state RJ?", orders_from_rj),
    # definition
    Question(7, "definition", "What was our revenue in March 2018?", revenue_march, revenue_march_mistake),
    Question(8, "definition", "What was our revenue in 2017?", revenue_2017, revenue_2017_mistake),
    Question(9, "definition", "How many different customers have placed an order?", customer_count, customer_count_mistake),
    Question(10, "definition", "How many customers have placed more than one order?", returning_customers, returning_customers_mistake),
    # double counting
    Question(11, "double counting", "Take all orders that contain at least one item from the category health_beauty (English name). What is the total amount paid for these orders?", paid_health_beauty, paid_health_beauty_mistake),
    Question(12, "double counting", "What is the total freight_value of all orders that were paid at least partly with a voucher?", freight_voucher, freight_voucher_mistake),
    Question(13, "double counting", "What was the average total amount paid per order, for orders placed in November 2017?", average_paid_nov, average_paid_nov_mistake),
    Question(14, "double counting", "What is the average score of the reviews written for orders that contain at least one item from the category bed_bath_table (English name)?", review_bed_bath, review_bed_bath_mistake),
    Question(15, "double counting", "Take all orders that contain at least one item from a seller in the state SP. What is the total amount paid by credit card for these orders?", card_sp_sellers, card_sp_sellers_mistake),
    # incomplete months
    Question(16, "incomplete months", "In which month was our revenue lowest? Answer as YYYY-MM.", lowest_month, lowest_month_mistake),
    Question(17, "incomplete months", "How many orders do we receive in an average month?", orders_per_month, orders_per_month_mistake),
    Question(18, "incomplete months", "By what percentage was the average number of orders per month higher in 2018 than in 2017?", monthly_growth, monthly_growth_mistake),
    # lost rows
    Question(19, "lost rows", "What is the average number of items per order, over all orders with status 'canceled'?", canceled_items, canceled_items_mistake),
    Question(20, "lost rows", "What percentage of all rows in the items table belong to the category health_beauty (English name)?", health_beauty_share, health_beauty_share_mistake),
]
