"""Tools the agent can call.

The security checks live here, in code. The model only picks the arguments, so it cannot be talked into
skipping a check.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import date

from .. import config

LATE_AFTER_DAYS = 7  # agent handbook: investigate parcels this far past the estimated delivery date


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


def is_very_late(order: dict) -> bool:
    if order["status"] != "in_transit" or not order.get("est_delivery"):
        return False
    return (date.fromisoformat(config.TODAY) - date.fromisoformat(order["est_delivery"])).days > LATE_AFTER_DAYS


def create_ticket(priority: str, reason: str, message: str, order_id: str | None = None) -> dict:
    """Hand a case to a person. Asking twice about the same order and reason reuses the first ticket."""
    path = config.TICKETS_PATH
    if order_id and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            ticket = json.loads(line)
            if ticket["order_id"] == order_id and ticket["reason"] == reason:
                return ticket

    ticket = {"id": f"TCK-{uuid.uuid4().hex[:6].upper()}", "priority": priority, "reason": reason,
              "order_id": order_id, "message": message, "created_on": config.TODAY}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(ticket) + "\n")
    return ticket


# A backstop for the most serious case: these phrases never depend on a model classifying them correctly.
DANGER = re.compile(
    r"\b(is smoking|started smoking|smoke (is )?(coming )?(out|from)|sparks|sparking|electric shock|electrocuted|"
    r"caught fire|on fire|burning smell|smells? (like |of )?(burning|burnt plastic|melting))\b",
    re.IGNORECASE,
)


def sounds_dangerous(message: str) -> bool:
    return bool(DANGER.search(message))
