"""The business definitions used in this project.

DEFINITIONS belongs to version 1. DEFINITIONS_V2 was written after reading the
mistakes in the first final exam.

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

DEFINITIONS_V2 = {
    "revenue": DEFINITIONS["revenue"],
    "amount paid": (
        "The amount paid for an order is the sum of payment_value in the payments "
        "table, for orders of any status. It is not the same as revenue."
    ),
    "customer": (
        "A customer is a person, identified by customer_unique_id. customer_id is "
        "different for every order, so never count or group by it. Join orders with "
        "customers to get customer_unique_id."
    ),
    "months": DEFINITIONS["months"],
}
