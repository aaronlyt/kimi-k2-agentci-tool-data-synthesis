"""Travel Booking Platform scenario (§2 / Alg-8, §A.1 line 328).

§A.1 line 328 (verbatim)::

    (4) Travel Booking Platform. This scenario simulates a standard ticketing
    system, enabling users to complete end-to-end operations including
    flight/train ticket inquiry, booking, payment, rescheduling, and
    cancellation. The system incorporates fare checking, seat selection, and
    order management functionalities, capable of handling itinerary changes
    and related ticket adjustments. It covers the complete user journey from
    search to ticket issuance.

Named functional modules (§A.1 line 328, captured exactly — eight modules):

    ticket_inquiry (flight/train), booking, payment, rescheduling,
    cancellation, fare_checking, seat_selection, order_management

Core state variables (§A.1 line 328 "from search to ticket issuance" +
"seat selection" + "order management" + "payment"; §3.1.1 line 67 examples
"order status, account balance"):

    ticket_inquiry_result, order_status, selected_seat, payment_status,
    account_balance

The complete per-attribute schema and the full precondition predicate list
are `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]`; each
module below carries a concrete handler that mutates the :class:`Instance`
via the dynamic-attribute-management system (Alg-6 component b) and the
paper-named preconditions.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
travel.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import Any

from toolsynth.environment.sandbox.base import FunctionalInterface
from toolsynth.environment.sandbox.base import Instance
from toolsynth.environment.sandbox.scenarios.base import Scenario


def _ticket_inquiry_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Inquire about flight or train tickets (§A.1 line 328 "flight/train
    ticket inquiry"). Records the inquiry result on the instance so booking
    can reference it."""
    ticket_type = arguments.get("ticket_type", "flight")
    origin = arguments.get("origin", "")
    destination = arguments.get("destination", "")
    date = arguments.get("date", "")
    result = {
        "ticket_type": ticket_type,
        "origin": origin,
        "destination": destination,
        "date": date,
        "options": arguments.get("options", []),
    }
    instance.apply_transition("ticket_inquiry_result", result)
    return {"inquiry": result}


def _fare_checking_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Check the fare for an option (§A.1 line 328 "fare checking")."""
    inquiry = instance.attributes.get("ticket_inquiry_result") or {}
    fare = arguments.get("fare", 0)
    return {"inquiry": inquiry, "fare": fare}


def _seat_selection_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Select a seat (§A.1 line 328 "seat selection"). Records the chosen
    seat on the instance."""
    seat = arguments.get("seat", "")
    instance.apply_transition("selected_seat", seat)
    return {"selected_seat": seat}


def _booking_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Book a ticket (§A.1 line 328 "booking"). Moves ``order_status`` to
    "booked" and records the booking detail on the order."""
    inquiry = instance.attributes.get("ticket_inquiry_result") or {}
    if not inquiry:
        return {"error": "no ticket inquiry result to book; run ticket_inquiry first"}
    order = {
        "inquiry": inquiry,
        "seat": instance.attributes.get("selected_seat"),
        "fare": arguments.get("fare", 0),
    }
    instance.apply_transition("order_status", "booked")
    instance.apply_transition("current_order", order)
    return {"order": order, "order_status": "booked"}


def _payment_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Pay for the booked order (§A.1 line 328 "payment"). Debits the order's
    recorded fare from the account balance and moves ``payment_status`` to
    "paid" / ``order_status`` to "issued".

    The fare is read from the booked ``current_order`` (the single source of
    truth set at booking time), NOT from the arguments — so the debited
    amount and ``current_order.fare`` can never diverge (the prior bug where
    ``booking(fare=X)`` then ``payment(fare=Y)`` debited Y but recorded X).
    """
    order = instance.attributes.get("current_order") or {}
    fare = order.get("fare", 0)
    balance = instance.attributes.get("account_balance", 0)
    new_balance = balance - fare
    instance.apply_transition("account_balance", new_balance)
    instance.apply_transition("payment_status", "paid")
    instance.apply_transition("order_status", "issued")
    return {"payment_status": "paid", "order_status": "issued",
            "account_balance": new_balance}


def _rescheduling_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Reschedule the booked ticket to a new date/time (§A.1 line 328
    "rescheduling ... itinerary changes")."""
    new_date = arguments.get("new_date", "")
    inquiry = dict(instance.attributes.get("ticket_inquiry_result") or {})
    if inquiry:
        inquiry["date"] = new_date
        instance.apply_transition("ticket_inquiry_result", inquiry)
    # Copy before mutating: ``attributes.get`` hands back the LIVE dict, so
    # editing it in place also changes the "before" side of the transition and
    # the monitor's before/after delta comes out empty (cf. the ``dict(...)``
    # copy above for ``ticket_inquiry_result``).
    order = dict(instance.attributes.get("current_order") or {})
    if order:
        order["inquiry"] = inquiry
        instance.apply_transition("current_order", order)
    return {"rescheduled_to": new_date}


def _cancellation_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Cancel the order (§A.1 line 328 "cancellation"). Refunds a paid
    fare."""
    payment = instance.attributes.get("payment_status", "unpaid")
    order = instance.attributes.get("current_order") or {}
    refund = order.get("fare", 0) if payment == "paid" else 0
    if refund:
        balance = instance.attributes.get("account_balance", 0)
        instance.apply_transition("account_balance", balance + refund)
    instance.apply_transition("order_status", "cancelled")
    instance.apply_transition("payment_status", "refunded" if refund else "unpaid")
    return {"order_status": "cancelled", "refund": refund}


def _order_management_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Manage / query the current order (§A.1 line 328 "order management").
    Read-only query, or updates the order notes."""
    action = arguments.get("action", "query")
    order = instance.attributes.get("current_order")
    status = instance.attributes.get("order_status", "none")
    if action == "query":
        return {"order": order, "order_status": status}
    if action == "update_notes" and order:
        notes = arguments.get("notes", "")
        order = dict(order)
        order["notes"] = notes
        instance.apply_transition("current_order", order)
        return {"order": order}
    return {"order": order, "order_status": status}


def _booking_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Booking requires a prior ticket-inquiry result (§A.1 line 328 "from
    search to ticket issuance")."""
    return instance.attributes.get("ticket_inquiry_result") is not None


def _payment_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Payment requires a booked order whose recorded fare is covered by the
    balance (§A.1 line 328 "booking, payment"; Appendix B.1 line 342 "balance
    status"). The fare is the order's fare (set at booking), not an argument,
    so the precondition and the debit always agree on the amount."""
    if instance.attributes.get("order_status") != "booked":
        return False
    order = instance.attributes.get("current_order") or {}
    fare = order.get("fare", 0)
    return instance.attributes.get("account_balance", 0) >= fare


def _rescheduling_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Rescheduling requires an active, non-cancelled order (§A.1 line 328
    "handling itinerary changes and related ticket adjustments")."""
    status = instance.attributes.get("order_status", "none")
    return status in ("booked", "issued")


def _cancellation_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Cancellation requires an active order that has not already been
    cancelled (§A.1 line 328 "cancellation")."""
    status = instance.attributes.get("order_status", "none")
    return status not in ("none", "cancelled")


class TravelScenario(Scenario):
    """Travel Booking Platform (§A.1 line 328).

    Registers the eight named functional modules and declares the paper-named
    core state variables (§A.1 line 328 ticket/order/seat/payment state;
    §3.1.1 line 67 ``account_balance``).
    """

    #: §A.1 line 328 ticket inquiry + order status + seat + payment, and
    #: §3.1.1 line 67 account_balance.
    core_state_variables = [
        "ticket_inquiry_result",
        "order_status",
        "selected_seat",
        "payment_status",
        "account_balance",
        "current_order",
    ]

    initial_state: dict[str, Any] = {
        "ticket_inquiry_result": None,
        "order_status": "none",
        "selected_seat": None,
        "payment_status": "unpaid",
        "account_balance": 0,
        "current_order": None,
    }

    interfaces: list[FunctionalInterface] = [
        FunctionalInterface(
            name="ticket_inquiry",
            params_schema={
                "ticket_type": {"type": "string", "required": True,
                                "enum": ["flight", "train"]},
                "origin": {"type": "string", "required": True},
                "destination": {"type": "string", "required": True},
                "date": {"type": "string", "required": True},
                "options": {"type": "array"},
            },
            preconditions=None,
            handler=_ticket_inquiry_handler,
            description=(
                "Inquire about flight or train tickets for a route and date "
                "(§A.1 line 328 flight/train ticket inquiry)."),
        ),
        FunctionalInterface(
            name="booking",
            params_schema={
                "fare": {"type": "number", "required": True},
            },
            preconditions=(
                _booking_precondition,
                "Cannot book: please run ticket_inquiry first to select a "
                "ticket (§A.1 line 328 from search to ticket issuance).",
            ),
            handler=_booking_handler,
            description=(
                "Book the ticket selected by a prior ticket inquiry; the fare "
                "is required and recorded on the order (§A.1 line 328 booking)."),
        ),
        FunctionalInterface(
            name="payment",
            params_schema={},
            preconditions=(
                _payment_precondition,
                "Cannot pay: a booked order and sufficient account balance "
                "are required (§A.1 line 328 payment; Appendix B.1 line 342 "
                "balance status).",
            ),
            handler=_payment_handler,
            description=(
                "Pay for the booked order, debiting the fare recorded at "
                "booking; requires a booked order and sufficient balance "
                "(§A.1 line 328 payment)."),
        ),
        FunctionalInterface(
            name="rescheduling",
            params_schema={
                "new_date": {"type": "string", "required": True},
            },
            preconditions=(
                _rescheduling_precondition,
                "Cannot reschedule: an active (non-cancelled) order is "
                "required (§A.1 line 328 rescheduling).",
            ),
            handler=_rescheduling_handler,
            description=(
                "Reschedule the booked ticket to a new date; handles "
                "itinerary changes (§A.1 line 328 rescheduling)."),
        ),
        FunctionalInterface(
            name="cancellation",
            params_schema={
                "reason": {"type": "string"},
            },
            preconditions=(
                _cancellation_precondition,
                "Cannot cancel: no active order to cancel "
                "(§A.1 line 328 cancellation).",
            ),
            handler=_cancellation_handler,
            description=(
                "Cancel the current order and refund any paid fare "
                "(§A.1 line 328 cancellation)."),
        ),
        FunctionalInterface(
            name="fare_checking",
            params_schema={
                "fare": {"type": "number"},
            },
            preconditions=None,
            handler=_fare_checking_handler,
            description=(
                "Check the fare for an inquired ticket option "
                "(§A.1 line 328 fare checking)."),
        ),
        FunctionalInterface(
            name="seat_selection",
            params_schema={
                "seat": {"type": "string", "required": True},
            },
            preconditions=None,
            handler=_seat_selection_handler,
            description=(
                "Select a seat for the ticket under booking "
                "(§A.1 line 328 seat selection)."),
        ),
        FunctionalInterface(
            name="order_management",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["query", "update_notes"]},
                "notes": {"type": "string"},
            },
            preconditions=None,
            handler=_order_management_handler,
            description=(
                "Query or update the current travel order "
                "(§A.1 line 328 order management)."),
        ),
    ]

    def __init__(self) -> None:
        super().__init__()

    def build_task(self) -> dict[str, Any]:
        """[UNRESOLVED — §A.1 line 328] stand-in: inquiry → seat → book → pay.

        ``fare`` is 0 because the scenario's initial ``account_balance`` is 0
        (the payment precondition requires ``balance >= fare``); the full
        search-to-issuance flow is still exercised.
        """
        ideal_process: list[dict[str, Any]] = [
            {"name": "ticket_inquiry", "arguments": {
                "ticket_type": "flight", "origin": "PEK",
                "destination": "SHA", "date": "2026-08-01"}},
            {"name": "seat_selection", "arguments": {"seat": "12A"}},
            {"name": "booking", "arguments": {"fare": 0}},
            {"name": "payment", "arguments": {}},
        ]
        return {
            "question": (
                "Inquire about a flight from PEK to SHA on 2026-08-01, select "
                "seat 12A, book it, then pay for the order."),
            "scenario_prompt": (
                "You are a travel-booking assistant. Use the provided tools "
                "to complete the user's request step by step. (Figure 28 "
                "scenario prompt — [UNRESOLVED, Appendix D.3].)"),
            "scenario_type": "multi_turn",
            "ideal_process": ideal_process,
            "target": self._replay_to_target(ideal_process),
        }
