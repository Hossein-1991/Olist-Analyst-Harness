"""The second final exam: 40 new questions for version 2.

These questions were written without using any result of version 2, and
published before the test.
Questions 41 to 46 come from the project owner, who only thought about what a
shop manager wants to know. The mix of traps is the same as in the older exams.
"""
from exam.questions import (
    FIRST_MONTH, LAST_MONTH, Question, delivered_items, items_with_category,
    month, orders_in_category, year,
)


# ---------- small helpers ----------

def orders_with_customers(t):
    return t["orders"].merge(t["customers"], on="customer_id")


def paid_for(t, order_ids, payment_type=None):
    p = t["payments"]
    if payment_type:
        p = p[p["payment_type"] == payment_type]
    return p[p["order_id"].isin(order_ids)]


def orders_of_sellers(t, state):
    s = t["sellers"]
    ids = s.loc[s["seller_state"] == state, "seller_id"]
    return t["items"].loc[t["items"]["seller_id"].isin(ids), "order_id"]


def complete(per_month, first=FIRST_MONTH):
    return per_month.sort_index().loc[first:LAST_MONTH]


def days_late(t):
    """Orders with both delivery dates, and whether they came after the promised day."""
    o = t["orders"].dropna(subset=["order_delivered_customer_date"])
    return o.assign(late=o["order_delivered_customer_date"].dt.normalize()
                    > o["order_estimated_delivery_date"].dt.normalize())


# ---------- questions of the project owner ----------

def best_month(t):
    items = delivered_items(t)
    return complete(items.groupby(month(items))["price"].sum()).idxmax()


def most_pieces(t):
    return t["items"]["product_id"].value_counts().idxmax()


def most_pieces_mistake(t):  # counts orders, not pieces
    return t["items"].groupby("product_id")["order_id"].nunique().idxmax()


def most_frequent_customer(t):
    return orders_with_customers(t)["customer_unique_id"].value_counts().max()


def most_frequent_customer_mistake(t):
    return t["orders"]["customer_id"].value_counts().max()


def review_of_late_orders(t):
    o = days_late(t)
    return t["reviews"].loc[t["reviews"]["order_id"].isin(o.loc[o["late"], "order_id"]), "review_score"].mean()


def credit_card_share(t):
    p = t["payments"]
    return p.loc[p["payment_type"] == "credit_card", "payment_value"].sum() / p["payment_value"].sum() * 100


def orders_with_missing_values(t):
    return t["orders"].isna().any(axis=1).sum()


# ---------- no trap ----------

def delivery_days(t):
    o = t["orders"][t["orders"]["order_status"] == "delivered"]
    return (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.total_seconds().mean() / 86400


def sunday_orders(t):
    return (t["orders"]["order_purchase_timestamp"].dt.dayofweek == 6).sum()


def top_city(t):
    return orders_with_customers(t)["customer_city"].value_counts().idxmax()


def heavy_products(t):
    return (t["products"]["product_weight_g"] > 10000).sum()


def most_installments(t):
    return t["payments"]["payment_installments"].max()


def third_status(t):
    return t["orders"]["order_status"].value_counts().index[2]


def seller_cities(t):
    return t["sellers"]["seller_city"].nunique()


def evening_share(t):
    return (t["orders"]["order_purchase_timestamp"].dt.hour >= 18).mean() * 100


# ---------- definition ----------

def toys_items_2017(items):
    return items[(items["product_category_name_english"] == "toys") & (year(items) == 2017)]


def toys_revenue(t):
    items = toys_items_2017(items_with_category(t).merge(t["orders"], on="order_id"))
    return items.loc[items["order_status"] == "delivered", "price"].sum()


def toys_revenue_mistake(t):  # includes orders that were not delivered
    return toys_items_2017(items_with_category(t).merge(t["orders"], on="order_id"))["price"].sum()


def returning_share(t, column="customer_unique_id"):
    return (orders_with_customers(t).groupby(column).size() > 1).mean() * 100


def returning_share_mistake(t):
    return returning_share(t, "customer_id")


def customers_in_rj(t, column="customer_unique_id"):
    c = t["customers"]
    return c.loc[c["customer_state"] == "RJ", column].nunique()


def customers_in_rj_mistake(t):
    return customers_in_rj(t, "customer_id")


def perfume_customers(t, column="customer_unique_id"):
    o = orders_with_customers(t)
    return o.loc[o["order_id"].isin(orders_in_category(t, "perfumery")), column].nunique()


def perfume_customers_mistake(t):
    return perfume_customers(t, "customer_id")


def on_black_friday(rows):
    return rows["order_purchase_timestamp"].dt.strftime("%Y-%m-%d") == "2017-11-24"


def black_friday_revenue(t):
    items = delivered_items(t)
    return items.loc[on_black_friday(items), "price"].sum()


def black_friday_revenue_mistake(t):  # includes orders that were not delivered
    items = t["items"].merge(t["orders"], on="order_id")
    return items.loc[on_black_friday(items), "price"].sum()


def pr_sellers_2018(t, items):
    items = items.merge(t["sellers"], on="seller_id")
    return items.loc[(items["seller_state"] == "PR") & (year(items) == 2018), "price"].sum()


def pr_sellers_revenue(t):
    return pr_sellers_2018(t, delivered_items(t))


def pr_sellers_revenue_mistake(t):  # includes orders that were not delivered
    return pr_sellers_2018(t, t["items"].merge(t["orders"], on="order_id"))


# ---------- double counting ----------

def freight_per_order(t):
    return t["items"].groupby("order_id")["freight_value"].sum().mean()


def freight_per_order_mistake(t):  # average per item
    return t["items"]["freight_value"].mean()


def paid_furniture(t):
    return paid_for(t, orders_in_category(t, "furniture_decor"))["payment_value"].sum()


def paid_furniture_mistake(t):
    ids = orders_in_category(t, "furniture_decor").to_frame()
    return ids.merge(t["payments"], on="order_id")["payment_value"].sum()


def sports_orders(t):
    return orders_in_category(t, "sports_leisure").nunique()


def sports_orders_mistake(t):  # counts items
    return len(orders_in_category(t, "sports_leisure"))


def several_payment_types(t):
    return (t["payments"].groupby("order_id")["payment_type"].nunique() > 1).sum()


def several_payment_types_mistake(t):  # counts orders with several payment rows
    return (t["payments"].groupby("order_id").size() > 1).sum()


def price_one_star(t):
    r = t["reviews"]
    ids = r.loc[r["review_score"] == 1, "order_id"]
    return t["items"].loc[t["items"]["order_id"].isin(ids), "price"].sum()


def price_one_star_mistake(t):
    r = t["reviews"]
    return t["items"].merge(r[r["review_score"] == 1], on="order_id")["price"].sum()


def review_mg_sellers(t):
    r = t["reviews"]
    return r.loc[r["order_id"].isin(orders_of_sellers(t, "MG")), "review_score"].mean()


def review_mg_sellers_mistake(t):  # one row per item
    return orders_of_sellers(t, "MG").to_frame().merge(t["reviews"], on="order_id")["review_score"].mean()


def voucher_health(t):
    return paid_for(t, orders_in_category(t, "health_beauty"), "voucher")["payment_value"].sum()


def voucher_health_mistake(t):
    p = t["payments"]
    ids = orders_in_category(t, "health_beauty").to_frame()
    return ids.merge(p[p["payment_type"] == "voucher"], on="order_id")["payment_value"].sum()


def several_sellers(t):
    return (t["items"].groupby("order_id")["seller_id"].nunique() > 1).sum()


def several_sellers_mistake(t):  # counts orders with several items
    return (t["items"].groupby("order_id").size() > 1).sum()


def boleto_order_price(t):
    p = t["payments"]
    ids = p.loc[p["payment_type"] == "boleto", "order_id"]
    return t["items"][t["items"]["order_id"].isin(ids)].groupby("order_id")["price"].sum().mean()


def boleto_order_price_mistake(t):  # average per item
    p = t["payments"]
    ids = p.loc[p["payment_type"] == "boleto", "order_id"]
    return t["items"].loc[t["items"]["order_id"].isin(ids), "price"].mean()


def sp_payments(t):
    o = orders_with_customers(t)
    return paid_for(t, o.loc[o["customer_state"] == "SP", "order_id"])


def paid_per_sp_order(t):
    return sp_payments(t).groupby("order_id")["payment_value"].sum().mean()


def paid_per_sp_order_mistake(t):  # average per payment
    return sp_payments(t)["payment_value"].mean()


# ---------- incomplete months ----------

def paid_per_month(t):
    paid = t["orders"].merge(t["payments"], on="order_id")
    return paid.groupby(month(paid))["payment_value"].sum()


def average_paid_month(t):
    return complete(paid_per_month(t)).mean()


def average_paid_month_mistake(t):
    return paid_per_month(t).mean()


def items_2018_per_month(t):
    items = t["items"].merge(t["orders"], on="order_id")
    return items.groupby(month(items)).size().sort_index().loc["2018-01":]


def items_per_month_2018(t):
    return complete(items_2018_per_month(t)).mean()


def items_per_month_2018_mistake(t):
    return items_2018_per_month(t).mean()


def freight_per_month(t):
    items = t["items"].merge(t["orders"], on="order_id")
    return items.groupby(month(items))["freight_value"].sum()


def lowest_freight_month(t):
    return complete(freight_per_month(t)).idxmin()


def lowest_freight_month_mistake(t):
    return freight_per_month(t).idxmin()


def sp_orders_per_month(t):
    o = orders_with_customers(t)
    o = o[o["customer_state"] == "SP"]
    return month(o).value_counts()


def average_sp_orders(t):
    return complete(sp_orders_per_month(t)).mean()


def average_sp_orders_mistake(t):
    return sp_orders_per_month(t).mean()


def median_orders(t):
    return complete(month(t["orders"]).value_counts()).median()


def median_orders_mistake(t):
    return month(t["orders"]).value_counts().median()


def canceled_per_month(t):
    o = t["orders"]
    return month(o[o["order_status"] == "canceled"]).value_counts()


def average_canceled(t):
    return complete(canceled_per_month(t)).mean()


def average_canceled_mistake(t):
    return canceled_per_month(t).mean()


# ---------- lost rows ----------

def canceled_with_items(t):
    o = t["orders"]
    canceled = o[o["order_status"] == "canceled"]
    return canceled["order_id"].isin(t["items"]["order_id"]).mean() * 100


def canceled_with_items_mistake(t):  # after a join, every remaining order has items
    return 100.0


def watches_share(t):
    products = t["products"].merge(t["categories"], on="product_category_name", how="left")
    return (products["product_category_name_english"] == "watches_gifts").mean() * 100


def watches_share_mistake(t):  # leaves out products without a category
    products = t["products"].merge(t["categories"], on="product_category_name")
    return (products["product_category_name_english"] == "watches_gifts").mean() * 100


def five_star_orders_2018(t):
    o = t["orders"][year(t["orders"]) == 2018]
    r = t["reviews"]
    return o["order_id"].isin(r.loc[r["review_score"] == 5, "order_id"]).mean() * 100


def five_star_orders_2018_mistake(t):  # leaves out orders without a review
    o = t["orders"][year(t["orders"]) == 2018].merge(t["reviews"], on="order_id")
    return (o["review_score"] == 5).mean() * 100


def items_without_category(t):
    items = t["items"].merge(t["products"], on="product_id")
    return items["product_category_name"].isna().mean() * 100


def items_without_category_mistake(t):  # groupby and joins drop the empty category
    return 0.0


Q = Question
SECOND_FINAL_QUESTIONS = [
    # from the project owner
    Q(41, "none", "Which month had the highest revenue? Answer as YYYY-MM.", best_month),
    Q(42, "definition", "Which product did we sell the most pieces of? Give the product_id.", most_pieces, most_pieces_mistake),
    Q(43, "definition", "How many orders has our most frequent customer placed?", most_frequent_customer, most_frequent_customer_mistake),
    Q(44, "none", "What is the average review score of orders that reached the customer on a later calendar day than the estimated delivery date?", review_of_late_orders),
    Q(45, "none", "What percentage of all money paid (payment_value) was paid by credit card?", credit_card_share),
    Q(46, "none", "How many rows of the orders table have at least one missing value?", orders_with_missing_values),
    # no trap
    Q(47, "none", "For orders with status 'delivered', how many days pass on average between the purchase and the delivery to the customer? Include fractions of a day.", delivery_days),
    Q(48, "none", "How many orders were placed on a Sunday?", sunday_orders),
    Q(49, "none", "From which customer_city do the most orders come? Give the exact value.", top_city),
    Q(50, "none", "How many products weigh more than 10,000 g?", heavy_products),
    Q(51, "none", "What is the highest number of installments used in a payment?", most_installments),
    Q(52, "none", "Which order_status is the third most common? Give the exact value.", third_status),
    Q(53, "none", "In how many different cities (seller_city) are our sellers located?", seller_cities),
    Q(54, "none", "What percentage of all orders were placed at 18:00 or later in the day?", evening_share),
    # definition
    Q(55, "definition", "What was our revenue in the category toys (English name) in 2017?", toys_revenue, toys_revenue_mistake),
    Q(56, "definition", "What percentage of our customers have placed more than one order?", returning_share, returning_share_mistake),
    Q(57, "definition", "How many different customers do we have in the state RJ?", customers_in_rj, customers_in_rj_mistake),
    Q(58, "definition", "How many different customers have ordered at least one item from the category perfumery (English name)?", perfume_customers, perfume_customers_mistake),
    Q(59, "definition", "What was our revenue on Black Friday, 24 November 2017?", black_friday_revenue, black_friday_revenue_mistake),
    Q(60, "definition", "How much revenue came from sellers in the state PR in 2018?", pr_sellers_revenue, pr_sellers_revenue_mistake),
    # double counting
    Q(61, "double counting", "What is the average total freight per order, over all orders that contain at least one item?", freight_per_order, freight_per_order_mistake),
    Q(62, "double counting", "What is the total amount paid for orders that contain at least one item from the category furniture_decor (English name)?", paid_furniture, paid_furniture_mistake),
    Q(63, "double counting", "How many orders contain at least one item from the category sports_leisure (English name)?", sports_orders, sports_orders_mistake),
    Q(64, "double counting", "How many orders were paid with more than one payment_type?", several_payment_types, several_payment_types_mistake),
    Q(65, "double counting", "What is the total price (without freight) of all items in orders that received a review with score 1?", price_one_star, price_one_star_mistake),
    Q(66, "double counting", "What is the average score of the reviews written for orders that contain at least one item from a seller in the state MG?", review_mg_sellers, review_mg_sellers_mistake),
    Q(67, "double counting", "Take all orders that contain at least one item from the category health_beauty (English name). What is the total amount paid by voucher for these orders?", voucher_health, voucher_health_mistake),
    Q(68, "double counting", "How many orders contain items from more than one seller?", several_sellers, several_sellers_mistake),
    Q(69, "double counting", "Take all orders that were paid at least partly by boleto and contain at least one item. What is the average total item price per order (without freight)?", boleto_order_price, boleto_order_price_mistake),
    Q(70, "double counting", "What is the average total amount paid per order by customers in the state SP?", paid_per_sp_order, paid_per_sp_order_mistake),
    # incomplete months
    Q(71, "incomplete months", "What is the average total amount paid per month, over all orders?", average_paid_month, average_paid_month_mistake),
    Q(72, "incomplete months", "How many items did customers order in an average month of 2018?", items_per_month_2018, items_per_month_2018_mistake),
    Q(73, "incomplete months", "In which month was the total freight_value lowest? Answer as YYYY-MM.", lowest_freight_month, lowest_freight_month_mistake),
    Q(74, "incomplete months", "How many orders do we receive from customers in the state SP in an average month?", average_sp_orders, average_sp_orders_mistake),
    Q(75, "incomplete months", "What is the median number of orders per month?", median_orders, median_orders_mistake),
    Q(76, "incomplete months", "How many orders per month end up with the status 'canceled' on average? Count them in the month of purchase.", average_canceled, average_canceled_mistake),
    # lost rows
    Q(77, "lost rows", "What percentage of all orders with status 'canceled' contain at least one item?", canceled_with_items, canceled_with_items_mistake),
    Q(78, "lost rows", "What percentage of all products belong to the category watches_gifts (English name)?", watches_share, watches_share_mistake),
    Q(79, "lost rows", "What percentage of all orders placed in 2018 received at least one review with score 5?", five_star_orders_2018, five_star_orders_2018_mistake),
    Q(80, "lost rows", "What percentage of all rows in the items table belong to a product without a product_category_name?", items_without_category, items_without_category_mistake),
]
