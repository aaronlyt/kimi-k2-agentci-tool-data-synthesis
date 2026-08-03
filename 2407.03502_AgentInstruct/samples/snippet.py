"""acme_tasks — excerpt of a task-management library.

Only the ``create_task`` entry point is implemented in this excerpt. The
surrounding ``acme_tasks`` library (``list_tasks``, ``get_task``,
``update_task``, ``complete_task``, ``delete_task``, ``add_tag`` …) lives in
the rest of the package; see ``acme_tasks.transport``.

This file is a *code seed* for AgentInstruct's Tool Use skill: the API
Synthesizer reads it and emits a single ApiSpec for ``create_task``; the
``hypothesize`` strategy then expands that one API into the rest of the
library. The code is read as text by the synthesizer — it is never executed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Priority(str, Enum):
    """Urgency levels shared across the ``acme_tasks`` library."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


@dataclass
class Task:
    """A task record as stored by the Acme task service."""

    title: str
    project_id: str
    assignee: Optional[str] = None
    due_at: Optional[datetime] = None
    priority: Priority = Priority.NORMAL
    tags: list[str] = field(default_factory=list)
    description: Optional[str] = None
    # Server-assigned on create (echoed back by the service):
    id: Optional[str] = None
    created_at: Optional[datetime] = None


def create_task(
    title: str,
    project_id: str,
    *,
    assignee: Optional[str] = None,
    due_at: Optional[datetime] = None,
    priority: Priority = Priority.NORMAL,
    tags: Optional[list[str]] = None,
    description: Optional[str] = None,
) -> Task:
    """Create a new task in ``project_id`` and persist it to the Acme service.

    Primary write entry point of the ``acme_tasks`` library. The returned
    :class:`Task` carries the server-assigned ``id`` and ``created_at``.

    Args:
        title: Short human-readable summary of the task (required, non-empty).
        project_id: Id of the project to create the task under (required).
        assignee: Username or team id to assign the task to; left unassigned
            when omitted.
        due_at: When the task is due (UTC). Treated as unscheduled when
            omitted.
        priority: Urgency level — one of ``"low"``, ``"normal"``,
            ``"high"``, ``"urgent"``. Defaults to ``"normal"``.
        tags: Optional list of tag labels to attach to the task on creation.
        description: Optional long-form description / acceptance criteria.

    Returns:
        The created :class:`Task`, including the server-assigned fields.

    Raises:
        ValueError: If ``title`` is empty or ``priority`` is not a known level.
    """
    if not title or not title.strip():
        raise ValueError("title must be a non-empty string")
    priority = Priority(priority)  # coerce / validate from str

    task = Task(
        title=title.strip(),
        project_id=project_id,
        assignee=assignee,
        due_at=due_at,
        priority=priority,
        tags=list(tags) if tags else [],
        description=description,
    )
    # Persist via the shared transport (POST /v1/tasks) from the rest of the
    # acme_tasks package and merge the server-assigned fields back in.
    return _persist(task)


def _persist(task: Task) -> Task:
    """Placeholder for the package's shared HTTP transport.

    Kept local so this excerpt stays readable in isolation; the real
    implementation lives in ``acme_tasks.transport.post``.
    """
    raise NotImplementedError(
        "acme_tasks.transport.post is part of the surrounding library and is "
        "not implemented in this excerpt."
    )
