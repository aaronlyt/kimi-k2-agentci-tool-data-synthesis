"""The hierarchical API/tool context tree (ToolACE Alg-1, canonical port).

Guides tool synthesis: the **Speciation** step populates the tree from raw
documents; **Adaptation** samples subtrees from it (ToolACE paper.md
§2.1). Ported verbatim from ``ToolACE/src/toolace/tss/api_context_tree.py``
with one change: the depth/branching caps (historically module constants
``MAX_TREE_DEPTH`` / ``MAX_CHILDREN_PER_NODE``) are constructor parameters
owned by each method's config — both historical values are recorded in the
ToolACE method config.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Node:
    """One node of the :class:`ContextTree`.

    ``name`` is a domain name (``"Entertainment"``) for level-1 children of
    the root, or a functionality description (``"get the weather
    forecast"``) for deeper levels. ``depth`` is 0 at the root, 1 for a
    domain node, 2+ for functionality nodes.
    """

    name: str
    depth: int = 0
    parent: "Node | None" = None
    children: list["Node"] = field(default_factory=list)

    def walk(self) -> list["Node"]:
        """Return this node and every descendant in pre-order."""
        out: list[Node] = [self]
        for child in self.children:
            out.extend(child.walk())
        return out

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "depth": self.depth,
            "children": [c.to_json() for c in self.children],
        }

    @classmethod
    def from_json(cls, data: dict, parent: "Node | None" = None) -> "Node":
        node = cls(name=data["name"], depth=int(data.get("depth", 0)), parent=parent)
        for child_data in data.get("children") or []:
            node.children.append(cls.from_json(child_data, parent=node))
        return node


@dataclass
class Subtree:
    """A subtree rooted at one node of the :class:`ContextTree`.

    The ``diversity_level`` — the count of UNIQUE functionality nodes the
    subtree spans — feeds the synthesis prompt (a single-node subtree
    yields "an easy, straightforward purpose" tool; a multi-node subtree
    yields "more domain-specific and detailed capabilities").
    """

    root: Node

    @property
    def diversity_level(self) -> int:
        """Number of unique functionality nodes (depth >= 2) in this subtree."""
        return sum(1 for n in self.root.walk() if n.depth >= 2)

    def functionality_nodes(self) -> list[Node]:
        """The unique functionality nodes (depth >= 2) in this subtree."""
        return [n for n in self.root.walk() if n.depth >= 2]


class ContextTree:
    """Hierarchical domain -> functionality tree (Speciation output).

    Single synthetic root; level-1 children are domains; deeper nodes are
    recursively-generated functionalities. The depth/branching caps are
    the termination guarantee for the recursive expansion.
    """

    def __init__(
        self,
        root_name: str = "domains",
        *,
        max_depth: int,
        max_children_per_node: int,
    ) -> None:
        self.root = Node(name=root_name, depth=0, parent=None)
        self.max_depth = max_depth
        self.max_children_per_node = max_children_per_node

    # -- mutation -----------------------------------------------------------

    def insert_domain(self, name: str) -> Node:
        """Get-or-create the level-1 domain node ``<root>/<name>`` (idempotent)."""
        for child in self.root.children:
            if child.name == name:
                return child
        domain = Node(name=name, depth=1, parent=self.root)
        self.root.children.append(domain)
        return domain

    def add_functionality(self, parent: Node, name: str) -> Node | None:
        """Add a functionality child under ``parent`` if expansion is allowed.

        Returns ``None`` when the caps forbid expansion or a same-named
        child exists (dedupe — distinct functionalities are required).
        """
        if not self.can_expand(parent):
            return None
        for child in parent.children:
            if child.name == name:
                return child
        node = Node(name=name, depth=parent.depth + 1, parent=parent)
        parent.children.append(node)
        return node

    def can_expand(self, node: Node) -> bool:
        """Whether ``node`` may receive another functionality child.

        Enforces: node depth relative to its domain ancestor below
        ``max_depth``, and fewer than ``max_children_per_node`` children.
        """
        domain_depth = 1
        ancestor = node
        while ancestor.parent is not None and ancestor.parent is not self.root:
            ancestor = ancestor.parent
        if ancestor.parent is self.root:
            domain_depth = ancestor.depth
        if node.depth - domain_depth >= self.max_depth:
            return False
        if len(node.children) >= self.max_children_per_node:
            return False
        return True

    # -- sampling -----------------------------------------------------------

    def all_nodes(self) -> list[Node]:
        """Every node in the tree (root + descendants), pre-order."""
        return self.root.walk()

    def sample_subtree(self, rng: random.Random) -> Subtree:
        """Sample a subtree: root node uniform over all nodes.

        ``[INFERRED, ToolACE §2.1 line 56]`` — uniform-over-nodes root
        sampling yields both single-node and multi-node subtrees.
        """
        nodes = self.all_nodes()
        if not nodes:
            raise ValueError("Cannot sample a subtree from an empty tree")
        return Subtree(root=rng.choice(nodes))

    def unique_functionalities(self, subtree: Subtree) -> list[str]:
        """Unique functionality names covered by ``subtree``, discovery order."""
        seen: set[str] = set()
        names: list[str] = []
        for node in subtree.functionality_nodes():
            if node.name not in seen:
                seen.add(node.name)
                names.append(node.name)
        return names

    # -- (de)serialization --------------------------------------------------

    def to_json(self) -> dict:
        return {"root": self.root.to_json()}

    @classmethod
    def from_json(cls, data: dict, *, max_depth: int, max_children_per_node: int) -> "ContextTree":
        root = Node.from_json(data["root"])
        tree = cls.__new__(cls)
        tree.root = root
        tree.max_depth = max_depth
        tree.max_children_per_node = max_children_per_node
        return tree


__all__ = ["ContextTree", "Node", "Subtree"]
