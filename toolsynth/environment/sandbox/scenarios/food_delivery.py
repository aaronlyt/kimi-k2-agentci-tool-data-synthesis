"""Food Delivery Platform scenario (§2 / Alg-8, §A.1 line 324 + §3.1.1 line 67).

§A.1 line 324 (verbatim)::

    (2) Food Delivery Platform. This scenario simulates the core
    functionalities of a food delivery platform, primarily including merchant
    search, product browsing and ordering, order status tracking, and
    cancellation processing. The system implements essential operational
    procedures from merchant selection to order completion, supporting users
    throughout the entire food ordering experience.

§3.1.1 line 67 (verbatim)::

    ... specify each scenario's core state variables (e.g., order status,
    account balance) and intrinsic property sets.

Appendix B.1 line 342 (verbatim precondition example)::

    ... such as verifying account, merchant information, and balance status
    in food delivery orders, and providing user guidance in exceptional cases.

Named functional modules (§A.1 line 324, captured exactly):

    merchant_search, product_browsing, ordering, order_status_tracking,
    cancellation_processing

Core state variables (§3.1.1 line 67 names order_status and account_balance;
§A.1 line 324 "from merchant selection to order completion" implies the
selected merchant and current order/cart):

    order_status, account_balance, selected_merchant, current_order

Preconditions encode Appendix B.1 line 342 VERBATIM:
  - ordering verifies account (account_balance present / known),
    merchant information (selected_merchant set), and balance status
    (account_balance sufficient for the order amount).
The full precondition predicate list is `[UNRESOLVED — Appendix B.1 Figure 8]`;
the modules below carry the paper-named checks concretely.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
food_delivery.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import Any

from toolsynth.environment.sandbox.base import FunctionalInterface
from toolsynth.environment.sandbox.base import Instance
from toolsynth.environment.sandbox.scenarios.base import Scenario


def _merchant_search_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Search for a merchant by cuisine/keyword (§A.1 line 324 "merchant
    search"). Records the selected merchant on the instance."""
    keyword = arguments.get("keyword", "")
    # Record the selected merchant ("merchant selection", §A.1 line 324).
    merchant = {"name": arguments.get("merchant_name", keyword),
                "cuisine": keyword}
    instance.apply_transition("selected_merchant", merchant)
    return {"selected_merchant": merchant}


def _product_browsing_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Browse products for the selected merchant (§A.1 line 324 "product
    browsing"). Returns the merchant's product list."""
    merchant = instance.attributes.get("selected_merchant")
    products = arguments.get("products", [])
    return {"merchant": merchant, "products": products}


def _ordering_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Place an order (§A.1 line 324 "ordering").

    App. B.1 line 342 — verifying account, merchant information, and balance
    status. The precondition (below) already checked account / merchant /
    balance; here we debit the balance and move ``order_status`` from
    "none" to "placed" ("from merchant selection to order completion").
    """
    total = arguments.get("total", 0)
    items = arguments.get("items", [])
    balance = instance.attributes.get("account_balance", 0)
    new_balance = balance - total
    instance.apply_transition("account_balance", new_balance)
    order = {
        "items": items,
        "total": total,
        "merchant": instance.attributes.get("selected_merchant"),
    }
    instance.apply_transition("current_order", order)
    instance.apply_transition("order_status", "placed")
    return {"order": order, "order_status": "placed", "balance": new_balance}


def _order_status_tracking_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Track / advance the order status (§A.1 line 324 "order status
    tracking"). Advances placed -> confirmed -> delivered when ``advance`` is
    requested, or returns the current status when ``query``."""
    action = arguments.get("action", "query")
    current = instance.attributes.get("order_status", "none")
    if action == "advance":
        order_progression = ["none", "placed", "confirmed",
                             "preparing", "delivered"]
        try:
            idx = order_progression.index(current)
        except ValueError:
            idx = 0
        nxt = order_progression[min(idx + 1, len(order_progression) - 1)]
        instance.apply_transition("order_status", nxt)
        return {"order_status": nxt}
    return {"order_status": current}


def _cancellation_processing_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Cancel the current order (§A.1 line 324 "cancellation processing").

    Only an undelivered order can be cancelled; cancellation refunds the
    debited amount (App. B.1 line 342 "balance status in food delivery
    orders").
    """
    reason = arguments.get("reason", "")
    current = instance.attributes.get("order_status", "none")
    if current == "delivered":
        return {"error": "a delivered order cannot be cancelled"}
    order = instance.attributes.get("current_order") or {}
    refund = order.get("total", 0)
    if refund:
        balance = instance.attributes.get("account_balance", 0)
        instance.apply_transition("account_balance", balance + refund)
    instance.apply_transition("order_status", "cancelled")
    return {"order_status": "cancelled", "reason": reason, "refund": refund}


def _ordering_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Appendix B.1 line 342 (verbatim) — verifying account, merchant
    information, and balance status in food delivery orders."""
    balance = instance.attributes.get("account_balance")
    merchant = instance.attributes.get("selected_merchant")
    total = arguments.get("total", 0)
    if balance is None:
        return False
    if merchant is None:
        return False
    return balance >= total


def _cancellation_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Cancellation requires an active order that is not yet delivered
    (§A.1 line 324 "cancellation processing")."""
    status = instance.attributes.get("order_status", "none")
    return status not in ("none", "delivered", "cancelled")


class FoodDeliveryScenario(Scenario):
    """Food Delivery Platform (§A.1 line 324).

    Registers the five named functional modules and declares the
    paper-named core state variables (§3.1.1 line 67: ``order_status``,
    ``account_balance``; §A.1 line 324 implies the selected merchant + the
    current order). The ordering + cancellation preconditions encode
    Appendix B.1 line 342 verbatim.
    """

    #: §3.1.1 line 67 (order_status, account_balance) + §A.1 line 324
    #: selected merchant + current order.
    core_state_variables = [
        "order_status",
        "account_balance",
        "selected_merchant",
        "current_order",
    ]

    initial_state: dict[str, Any] = {
        "order_status": "none",
        "account_balance": 0,
        "selected_merchant": None,
        "current_order": None,
    }

    interfaces: list[FunctionalInterface] = [
        FunctionalInterface(
            name="merchant_search",
            params_schema={
                "keyword": {"type": "string", "required": True},
                "merchant_name": {"type": "string"},
            },
            preconditions=None,
            handler=_merchant_search_handler,
            description=(
                "Search for a food-delivery merchant by keyword and select it "
                "(§A.1 line 324 merchant search; merchant selection)."),
        ),
        FunctionalInterface(
            name="product_browsing",
            params_schema={
                "merchant_name": {"type": "string"},
                "products": {"type": "array"},
            },
            preconditions=None,
            handler=_product_browsing_handler,
            description=(
                "Browse the products offered by the selected merchant "
                "(§A.1 line 324 product browsing)."),
        ),
        FunctionalInterface(
            name="ordering",
            params_schema={
                "items": {"type": "array", "required": True},
                "total": {"type": "number", "required": True},
            },
            preconditions=(
                _ordering_precondition,
                # Appendix B.1 line 342 (verbatim) guidance.
                "Cannot place the order: please verify your account, confirm "
                "the merchant information, and ensure your balance status is "
                "sufficient (Appendix B.1 line 342).",
            ),
            handler=_ordering_handler,
            description=(
                "Place a food-delivery order against the selected merchant; "
                "verifies account, merchant information, and balance status "
                "(§A.1 line 324 ordering; Appendix B.1 line 342)."),
        ),
        FunctionalInterface(
            name="order_status_tracking",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["query", "advance"]},
            },
            preconditions=None,
            handler=_order_status_tracking_handler,
            description=(
                "Query or advance the order status from placement to "
                "completion (§A.1 line 324 order status tracking)."),
        ),
        FunctionalInterface(
            name="cancellation_processing",
            params_schema={
                "reason": {"type": "string"},
            },
            preconditions=(
                _cancellation_precondition,
                "Only an active, undelivered order can be cancelled; please "
                "provide a valid order and retry.",
            ),
            handler=_cancellation_processing_handler,
            description=(
                "Cancel the current order and refund the balance; only an "
                "undelivered order is cancellable (§A.1 line 324 "
                "cancellation processing; Appendix B.1 line 342 balance "
                "status)."),
        ),
    ]

    def __init__(self) -> None:
        super().__init__()

    def build_task(self) -> dict[str, Any]:
        """[UNRESOLVED — §A.1 line 324] stand-in: search → order → advance."""
        ideal_process: list[dict[str, Any]] = [
            {"name": "merchant_search",
             "arguments": {"keyword": "pizza", "merchant_name": "Pizza Place"}},
            {"name": "ordering",
             "arguments": {"items": ["margherita"], "total": 0}},
            {"name": "order_status_tracking", "arguments": {"action": "advance"}},
        ]
        return {
            "question": (
                "Find a pizza merchant, place an order for a margherita, "
                "then advance the order status."),
            "scenario_prompt": (
                "You are a food-delivery assistant. Use the provided tools "
                "to complete the user's request step by step. (Figure 28 "
                "scenario prompt — [UNRESOLVED, Appendix D.3].)"),
            "scenario_type": "multi_turn",
            "ideal_process": ideal_process,
            "target": self._replay_to_target(ideal_process),
        }
