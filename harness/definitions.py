"""The business definitions used in this project.

The exam answers follow these rules. In step 4, one version of the harness
will show them to the model and another will not, to measure if they help.
"""

DEFINITIONS = {
    "revenue": (
        "Revenue is the sum of item prices in orders with status 'delivered'. "
        "It does not include freight."
    ),
    "customer": (
        "A customer is a person, identified by customer_unique_id. "
        "customer_id is different for every order."
    ),
    "months": (
        "An order belongs to the month of its order_purchase_timestamp. The data "
        "is complete from 2017-01 to 2018-08. Use only these months when comparing "
        "months or calculating a monthly average."
    ),
}
