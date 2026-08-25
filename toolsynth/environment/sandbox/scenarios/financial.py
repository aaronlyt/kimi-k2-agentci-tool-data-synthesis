"""Financial Services scenario (§2 / Alg-8, §A.1 line 326 + §3.1.1 line 67).

§A.1 line 326 (verbatim)::

    (3) Financial Services Scenario. This module provides fundamental banking
    service simulations, primarily including: deposit/withdrawal
    transactions, account balance inquiries, fund transfers, and other
    routine banking operations, while also supporting loan applications and
    repayment processes. The system maintains detailed transaction records
    and can generate basic financial statements, replicating the core
    services of real banking systems.

§3.1.1 line 67 (verbatim)::

    ... specify each scenario's core state variables (e.g., order status,
    account balance) ...

Named functional modules (§A.1 line 326, captured exactly — eight modules):

    deposit, withdrawal, balance_inquiry, fund_transfer, loan_application,
    loan_repayment, transaction_records, financial_statements

Core state variables (§3.1.1 line 67 names ``account_balance``; §A.1 line
326 "detailed transaction records" and "loan applications and repayment
processes" name a transaction log and an outstanding-loan balance):

    account_balance, transaction_log, loan_balance

The complete per-attribute schema and the full precondition predicate list
are `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]`; each
module below carries a concrete handler that mutates the :class:`Instance`
via the dynamic-attribute-management system (Alg-6 component b) and the
paper-named preconditions.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
financial.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import Any

from toolsynth.environment.sandbox.base import FunctionalInterface
from toolsynth.environment.sandbox.base import Instance
from toolsynth.environment.sandbox.scenarios.base import Scenario


def _append_transaction(instance: Instance, kind: str, amount: float,
                        detail: dict[str, Any]) -> None:
    """Append a record to the transaction log (§A.1 line 326 "detailed
    transaction records").

    The record carries only ``kind`` / ``amount`` / ``detail`` — NO timestamp.
    A wall-clock ``ts`` would be non-deterministic and so could never match a
    target under End-to-End Accuracy's deep-equal (Alg-4), which grades
    ``transaction_log`` when it is a target attribute. The relative order of
    records (preserved by the list) is the only temporal information the
    grading needs.
    """
    log = list(instance.attributes.get("transaction_log", []))
    log.append({"kind": kind, "amount": amount, "detail": detail})
    instance.apply_transition("transaction_log", log)


def _is_positive_amount(amount: Any) -> bool:
    """Return True iff ``amount`` is a real (non-boolean) positive number.

    Guards every amount-bearing financial interface so a negative ``amount``
    cannot invert an operation (``deposit(-100)`` debiting, ``withdrawal(-100)``
    crediting) and a zero amount cannot produce a no-op record. ``bool`` is
    rejected explicitly because ``bool`` is a subclass of ``int`` in Python
    (Appendix B.1 line 342 "balance status ... providing user guidance
    in exceptional cases").
    """
    return (isinstance(amount, (int, float))
            and not isinstance(amount, bool)
            and amount > 0)


def _positive_amount(instance: Instance, arguments: dict[str, Any]) -> bool:
    """Precondition wrapper: the ``amount`` argument is a positive real number."""
    return _is_positive_amount(arguments.get("amount", 0))


def _deposit_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Deposit funds (§A.1 line 326 "deposit/withdrawal transactions")."""
    amount = arguments.get("amount", 0)
    balance = instance.attributes.get("account_balance", 0)
    new_balance = balance + amount
    instance.apply_transition("account_balance", new_balance)
    _append_transaction(instance, "deposit", amount, {})
    return {"account_balance": new_balance}


def _withdrawal_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Withdraw funds (§A.1 line 326 "deposit/withdrawal transactions")."""
    amount = arguments.get("amount", 0)
    balance = instance.attributes.get("account_balance", 0)
    new_balance = balance - amount
    instance.apply_transition("account_balance", new_balance)
    _append_transaction(instance, "withdrawal", amount, {})
    return {"account_balance": new_balance}


def _balance_inquiry_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Inquire about the account balance (§A.1 line 326 "account balance
    inquiries"). Read-only."""
    return {
        "account_balance": instance.attributes.get("account_balance", 0),
        "loan_balance": instance.attributes.get("loan_balance", 0),
    }


def _fund_transfer_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Transfer funds to another account (§A.1 line 326 "fund transfers")."""
    amount = arguments.get("amount", 0)
    recipient = arguments.get("recipient", "")
    balance = instance.attributes.get("account_balance", 0)
    new_balance = balance - amount
    instance.apply_transition("account_balance", new_balance)
    _append_transaction(instance, "fund_transfer", amount, {"recipient": recipient})
    return {"account_balance": new_balance, "recipient": recipient}


def _loan_application_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Apply for a loan (§A.1 line 326 "loan applications ... processes").
    Increments the outstanding loan balance."""
    amount = arguments.get("amount", 0)
    loan = instance.attributes.get("loan_balance", 0)
    balance = instance.attributes.get("account_balance", 0)
    new_loan = loan + amount
    instance.apply_transition("loan_balance", new_loan)
    instance.apply_transition("account_balance", balance + amount)
    _append_transaction(instance, "loan_application", amount, {})
    return {"loan_balance": new_loan}


def _loan_repayment_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Repay a loan (§A.1 line 326 "repayment processes"). Decrements the
    outstanding loan balance and the account balance."""
    amount = arguments.get("amount", 0)
    loan = instance.attributes.get("loan_balance", 0)
    balance = instance.attributes.get("account_balance", 0)
    new_loan = max(loan - amount, 0)
    instance.apply_transition("loan_balance", new_loan)
    instance.apply_transition("account_balance", balance - amount)
    _append_transaction(instance, "loan_repayment", amount, {})
    return {"loan_balance": new_loan}


def _transaction_records_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Return the transaction records (§A.1 line 326 "detailed transaction
    records"). Read-only; optionally filtered by kind."""
    log = list(instance.attributes.get("transaction_log", []))
    kind = arguments.get("kind")
    if kind:
        log = [e for e in log if e.get("kind") == kind]
    return {"records": log}


def _financial_statements_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Generate a basic financial statement (§A.1 line 326 "basic financial
    statements"). Summarizes balance + loan + transaction counts."""
    log = instance.attributes.get("transaction_log", [])
    return {
        "statement": {
            "account_balance": instance.attributes.get("account_balance", 0),
            "loan_balance": instance.attributes.get("loan_balance", 0),
            "transaction_count": len(log),
        },
    }


def _withdrawal_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """A withdrawal needs a positive amount and must not overdraw the account
    (§A.1 line 326 "routine banking operations"). Appendix B.1 line 342
    "balance status"."""
    amount = arguments.get("amount", 0)
    if not _is_positive_amount(amount):
        return False
    return instance.attributes.get("account_balance", 0) >= amount


def _fund_transfer_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """A fund transfer needs a positive amount, a recipient, and sufficient
    balance (§A.1 line 326 "fund transfers"; Appendix B.1 line 342 "balance
    status")."""
    amount = arguments.get("amount", 0)
    recipient = arguments.get("recipient", "")
    if not _is_positive_amount(amount):
        return False
    return bool(recipient) and instance.attributes.get("account_balance", 0) >= amount


def _loan_repayment_precondition(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """A loan repayment needs a positive amount and cannot exceed the
    outstanding loan balance (§A.1 line 326 "repayment processes")."""
    amount = arguments.get("amount", 0)
    if not _is_positive_amount(amount):
        return False
    return instance.attributes.get("loan_balance", 0) >= amount


class FinancialScenario(Scenario):
    """Financial Services Scenario (§A.1 line 326).

    Registers the eight named functional modules and declares the
    paper-named core state variables (§3.1.1 line 67 ``account_balance``;
    §A.1 line 326 "detailed transaction records" → ``transaction_log`` and
    "loan applications and repayment processes" → ``loan_balance``).
    """

    #: §3.1.1 line 67 account_balance + §A.1 line 326 transaction records
    #: + loan balance.
    core_state_variables = ["account_balance", "transaction_log", "loan_balance"]

    initial_state: dict[str, Any] = {
        "account_balance": 0,
        "transaction_log": [],
        "loan_balance": 0,
    }

    interfaces: list[FunctionalInterface] = [
        FunctionalInterface(
            name="deposit",
            params_schema={
                "amount": {"type": "number", "required": True},
            },
            preconditions=(
                _positive_amount,
                "The deposit amount must be a positive number; please correct "
                "it and retry (Appendix B.1 line 342 balance status).",
            ),
            handler=_deposit_handler,
            description=(
                "Deposit funds into the account (§A.1 line 326 "
                "deposit/withdrawal transactions)."),
        ),
        FunctionalInterface(
            name="withdrawal",
            params_schema={
                "amount": {"type": "number", "required": True},
            },
            preconditions=(
                _withdrawal_precondition,
                "Insufficient balance for this withdrawal; please verify your "
                "balance status and retry (Appendix B.1 line 342).",
            ),
            handler=_withdrawal_handler,
            description=(
                "Withdraw funds from the account; requires sufficient balance "
                "(§A.1 line 326 deposit/withdrawal transactions)."),
        ),
        FunctionalInterface(
            name="balance_inquiry",
            params_schema={},
            preconditions=None,
            handler=_balance_inquiry_handler,
            description=(
                "Inquire about the current account and loan balance "
                "(§A.1 line 326 account balance inquiries)."),
        ),
        FunctionalInterface(
            name="fund_transfer",
            params_schema={
                "recipient": {"type": "string", "required": True},
                "amount": {"type": "number", "required": True},
            },
            preconditions=(
                _fund_transfer_precondition,
                "Cannot transfer: a recipient and sufficient balance are "
                "required (§A.1 line 326 fund transfers; Appendix B.1 line "
                "342 balance status).",
            ),
            handler=_fund_transfer_handler,
            description=(
                "Transfer funds to another account (§A.1 line 326 fund "
                "transfers)."),
        ),
        FunctionalInterface(
            name="loan_application",
            params_schema={
                "amount": {"type": "number", "required": True},
            },
            preconditions=(
                _positive_amount,
                "The loan application amount must be a positive number; please "
                "correct it and retry (§A.1 line 326 loan applications).",
            ),
            handler=_loan_application_handler,
            description=(
                "Apply for a loan (§A.1 line 326 loan applications)."),
        ),
        FunctionalInterface(
            name="loan_repayment",
            params_schema={
                "amount": {"type": "number", "required": True},
            },
            preconditions=(
                _loan_repayment_precondition,
                "Repayment amount exceeds the outstanding loan balance; "
                "please verify and retry (§A.1 line 326 repayment "
                "processes).",
            ),
            handler=_loan_repayment_handler,
            description=(
                "Repay an outstanding loan (§A.1 line 326 repayment "
                "processes)."),
        ),
        FunctionalInterface(
            name="transaction_records",
            params_schema={
                "kind": {"type": "string",
                         "enum": ["deposit", "withdrawal", "fund_transfer",
                                  "loan_application", "loan_repayment"]},
            },
            preconditions=None,
            handler=_transaction_records_handler,
            description=(
                "Retrieve detailed transaction records, optionally filtered "
                "by kind (§A.1 line 326 detailed transaction records)."),
        ),
        FunctionalInterface(
            name="financial_statements",
            params_schema={},
            preconditions=None,
            handler=_financial_statements_handler,
            description=(
                "Generate a basic financial statement summarizing balances "
                "and transaction counts (§A.1 line 326 basic financial "
                "statements)."),
        ),
    ]

    def __init__(self) -> None:
        super().__init__()

    def build_task(self) -> dict[str, Any]:
        """[UNRESOLVED — §A.1 line 326] stand-in: deposit then transfer."""
        ideal_process: list[dict[str, Any]] = [
            {"name": "deposit", "arguments": {"amount": 500}},
            {"name": "fund_transfer",
             "arguments": {"recipient": "savings", "amount": 200}},
        ]
        return {
            "question": (
                "Deposit 500 into my account, then transfer 200 to the "
                "savings account."),
            "scenario_prompt": (
                "You are a banking assistant. Use the provided tools to "
                "complete the user's request step by step. (Figure 28 "
                "scenario prompt — [UNRESOLVED, Appendix D.3].)"),
            "scenario_type": "multi_turn",
            "ideal_process": ideal_process,
            "target": self._replay_to_target(ideal_process),
        }
