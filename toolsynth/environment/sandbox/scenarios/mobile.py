"""Mobile Application Simulation scenario (§2 / Alg-8, §A.1 line 322).

§A.1 line 322 (verbatim)::

    (1) Mobile Application Simulation. The mobile application scenario
    provides digital lifestyle functionalities including communication
    services, integrated reminder and memo management systems, and alarm
    configuration capabilities. This environment simulates core smartphone
    operations with particular attention to notification handling and
    scheduling precision.

Named functional modules (§A.1 line 322, captured exactly — no module the
paper does not name is added):

    communication_services, reminder_management, memo_management,
    alarm_configuration

Core state variables (§A.1 line 322 "notification handling and scheduling
precision"):

    notifications, reminders, memos, alarms

The full per-attribute schema and the complete precondition predicate list
are `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` (the paper
does not enumerate them); each module below has a concrete handler that
mutates the :class:`Instance` via the dynamic-attribute-management system
(Alg-6 component b) but the attribute shapes are minimal-surface.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
mobile.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import Any

from toolsynth.environment.sandbox.base import FunctionalInterface
from toolsynth.environment.sandbox.base import Instance
from toolsynth.environment.sandbox.scenarios.base import Scenario


def _communication_services_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Send or read a message; records a notification (§A.1 line 322).

    "communication services" + "particular attention to notification
    handling" (§A.1 line 322). Appends to the notifications list so a later
    End-to-End-Accuracy grade (Alg-4) can observe the effect.
    """
    action = arguments.get("action", "send")
    recipient = arguments.get("recipient", "")
    content = arguments.get("content", "")
    # Shallow-copy EACH notification dict (not just the list) so the read
    # action's in-place ``entry["read"] = True`` mutates fresh dicts, never
    # the dicts still referenced by the prior snapshot. Otherwise the
    # transition log's old-value (§3.1.1 line 69 "real-time state-transition
    # monitoring") would already show read=True, corrupting the before/after
    # record. Notification records are flat scalar dicts, so a per-element
    # dict() copy is sufficient.
    notifications = [dict(n) for n in instance.attributes.get("notifications", [])]
    if action == "read":
        unread = [n for n in notifications if not n.get("read")]
        for entry in unread:
            entry["read"] = True
        instance.apply_transition("notifications", notifications)
        return {"action": "read", "messages": unread}
    record = {"recipient": recipient, "content": content, "read": False}
    notifications.append(record)
    instance.apply_transition("notifications", notifications)
    return {"action": action, "recorded": record}


def _reminder_management_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Create or delete a reminder (§A.1 line 322 "reminder ... management").

    "scheduling precision" (§A.1 line 322) — reminders are keyed by their
    title so a delete is well-defined.
    """
    reminders = list(instance.attributes.get("reminders", []))
    action = arguments.get("action", "create")
    if action == "delete":
        title = arguments.get("title", "")
        remaining = [r for r in reminders if r.get("title") != title]
        instance.apply_transition("reminders", remaining)
        return {"action": "delete", "title": title}
    reminder = {
        "title": arguments.get("title", ""),
        "description": arguments.get("description", ""),
        "time": arguments.get("time", ""),
    }
    reminders.append(reminder)
    instance.apply_transition("reminders", reminders)
    return {"action": action, "reminder": reminder}


def _memo_management_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Create or update a memo (§A.1 line 322 "memo management systems").

    "integrated reminder and memo management systems" — memos are keyed by
    title; an update overwrites the prior body.
    """
    memos = dict(instance.attributes.get("memos", {}))
    title = arguments.get("title", "")
    body = arguments.get("body", "")
    memos[title] = body
    instance.apply_transition("memos", memos)
    return {"action": arguments.get("action", "save"), "title": title}


def _alarm_configuration_handler(
    instance: Instance, arguments: dict[str, Any],
) -> dict[str, Any]:
    """Set or clear an alarm (§A.1 line 322 "alarm configuration capabilities").

    "scheduling precision" — alarms are keyed by their time.
    """
    alarms = dict(instance.attributes.get("alarms", {}))
    action = arguments.get("action", "set")
    time = arguments.get("time", "")
    if action == "clear":
        alarms.pop(time, None)
        instance.apply_transition("alarms", alarms)
        return {"action": "clear", "time": time}
    alarms[time] = {
        "time": time,
        "label": arguments.get("label", ""),
        "enabled": True,
    }
    instance.apply_transition("alarms", alarms)
    return {"action": action, "alarm": alarms[time]}


def _reminder_requires_title(
    instance: Instance, arguments: dict[str, Any],
) -> bool:
    """Precondition: a reminder needs a title (Appendix B.1 line 342
    interaction-rule analogue for mobile — provide user guidance when the
    request cannot be executed)."""
    return bool(arguments.get("title"))


def _alarm_requires_time(instance: Instance, arguments: dict[str, Any]) -> bool:
    """Precondition: an alarm needs a time (§A.1 line 322 "scheduling
    precision")."""
    return bool(arguments.get("time"))


class MobileScenario(Scenario):
    """Mobile Application Simulation (§A.1 line 322).

    Registers the four named functional modules as :class:`FunctionalInterface`
    objects and declares the four core state variables the paper names
    ("notification handling and scheduling precision", §A.1 line 322).
    """

    #: §A.1 line 322 — "notification handling and scheduling precision".
    core_state_variables = ["notifications", "reminders", "memos", "alarms"]

    initial_state: dict[str, Any] = {
        "notifications": [],
        "reminders": [],
        "memos": {},
        "alarms": {},
    }

    interfaces: list[FunctionalInterface] = [
        FunctionalInterface(
            name="communication_services",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["send", "read"]},
                "recipient": {"type": "string"},
                "content": {"type": "string"},
            },
            preconditions=None,
            handler=_communication_services_handler,
            description=(
                "Send or read mobile communication messages "
                "(§A.1 line 322 communication services, notification "
                "handling)."),
        ),
        FunctionalInterface(
            name="reminder_management",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["create", "delete"]},
                "title": {"type": "string", "required": True},
                "description": {"type": "string"},
                "time": {"type": "string"},
            },
            preconditions=(
                _reminder_requires_title,
                "A reminder requires a title; please provide one and retry.",
            ),
            handler=_reminder_management_handler,
            description=(
                "Create or delete a reminder "
                "(§A.1 line 322 reminder management, scheduling precision)."),
        ),
        FunctionalInterface(
            name="memo_management",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["save"]},
                "title": {"type": "string", "required": True},
                "body": {"type": "string"},
            },
            preconditions=None,
            handler=_memo_management_handler,
            description=(
                "Create or update a memo (§A.1 line 322 memo management "
                "systems)."),
        ),
        FunctionalInterface(
            name="alarm_configuration",
            params_schema={
                "action": {"type": "string", "required": True,
                           "enum": ["set", "clear"]},
                "time": {"type": "string", "required": True},
                "label": {"type": "string"},
            },
            preconditions=(
                _alarm_requires_time,
                "An alarm requires a time; please provide the alarm time "
                "and retry.",
            ),
            handler=_alarm_configuration_handler,
            description=(
                "Set or clear an alarm (§A.1 line 322 alarm configuration "
                "capabilities, scheduling precision)."),
        ),
    ]

    def __init__(self) -> None:
        super().__init__()

    def build_task(self) -> dict[str, Any]:
        """[UNRESOLVED — §A.1 line 322] stand-in: create a reminder + save a memo."""
        ideal_process: list[dict[str, Any]] = [
            {"name": "reminder_management",
             "arguments": {"action": "create", "title": "Buy milk"}},
            {"name": "memo_management",
             "arguments": {"action": "save", "title": "shopping", "body": "milk"}},
        ]
        return {
            "question": (
                "Create a reminder titled 'Buy milk', then save a memo "
                "titled 'shopping' with body 'milk'."),
            "scenario_prompt": (
                "You are a mobile-device assistant. Use the provided tools "
                "to complete the user's request step by step. (Figure 28 "
                "scenario prompt — [UNRESOLVED, Appendix D.3].)"),
            "scenario_type": "multi_turn",
            "ideal_process": ideal_process,
            "target": self._replay_to_target(ideal_process),
        }
