"""Tools the agent can call.

The security checks live here, in code. The model only picks the arguments, so it cannot be talked into
skipping a check.
"""
from __future__ import annotations

import json

from .. import config


def lookup_order(order_id: str, email: str) -> dict | None:
    """Look up one order. Needs both the order number and the email address on the order.

    Args:
        order_id: order number, for example KB-12345
        email: email address the customer gave
    """
    orders = json.loads(config.ORDERS_PATH.read_text(encoding="utf-8"))["orders"]
    for order in orders:
        same_id = order["order_id"].casefold() == order_id.strip().casefold()
        if same_id and order["customer_email"].casefold() == email.strip().casefold():
            return {key: value for key, value in order.items() if key != "customer_email"}
    return None  # unknown order and wrong email look the same, so nobody can probe which orders exist


def stated_by_customer(order_id: str, email: str, message: str) -> bool:
    """Both values must really be in the message, so the model cannot make them up."""
    def letters_and_digits(text: str) -> str:
        return "".join(c for c in text.casefold() if c.isalnum())

    if not order_id or not email:
        return False
    return letters_and_digits(order_id) in letters_and_digits(message) and email.casefold() in message.casefold()
