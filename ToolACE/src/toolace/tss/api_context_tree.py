"""The hierarchical API context tree that guides ToolACE API synthesis.

This module realizes the data structure Alg-1 (Tool Self-Evolution Synthesis,
paper.md Sec. 2.1 lines 48-60) builds and consumes:

* the **Speciation** step (Sec. 2.1 line 52 -- "we propose to create a
  hierarchical API context tree to guide the synthesis process with possible
  API domains and functionalities") populates this tree from raw documents; and
* the **Adaptation** step (Sec. 2.1 line 56 -- "we sample a subtree and obtain
  unique functionalities from the API context tree for each individual API")
  draws subtrees from it.

Structure (Figure 9, Appendix A, line 288 -- an Entertainment subtree example):

* a single root (``"domains"``);
* one child per extracted **domain** (e.g. ``Entertainment``); and
* recursively-generated **functionality** children under each domain node (e.g.
  "get the weather forecast", "get the stock price", "send an email", Sec. 2.1
  line 54), capped at ``MAX_TREE_DEPTH`` levels below the domain node and at
  ``MAX_CHILDREN_PER_NODE`` children per node. The depth / branching caps are
  the termination guarantee for the otherwise-uncapped recursion ("recursively
  generated at each step", Sec. 2.1 line 54).

Ties to: ``§2 / Alg-1`` (Speciation + Adaptation); ``§1`` (no external package
-- stdlib ``dataclasses`` only). The persistence layer in
``src/toolace/api_pool_io.py`` round-trips a tree via :meth:`ContextTree.to_json`
/ :meth:`ContextTree.from_json` so SDG/DLV can consume the tree without
re-running TSS.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..config import MAX_CHILDREN_PER_NODE, MAX_TREE_DEPTH


@dataclass
class Node:
    """One node of the :class:`ContextTree`.

    ``name`` is the node's label -- a domain name (``"Entertainment"``) for the
    level-1 children of the root, or a functionality description
    (``"get the weather forecast"``, Sec. 2.1 line 54) for the deeper levels.
    ``depth`` is 0 at the root, 1 for a domain node, 2..``MAX_TREE_DEPTH``+1 for
    functionality nodes (``can_expand`` enforces the cap relative to the
    DOMAIN level, see :meth:`ContextTree.can_expand`). ``parent`` is the parent
    node (``None`` for the root) and ``children`` the ordered list of child
    nodes.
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

    Adaptation samples one of these per evolved API (Sec. 2.1 line 56). The
    ``diversity_level`` -- the count of UNIQUE functionality nodes the subtree
    spans -- is the diversity level Alg-1 passes into the evolution prompt
    (Step S3.2): a single-node subtree yields "an easy, straightforward
    purpose" API; a multi-node subtree yields "more domain-specific and
    detailed capabilities" (Sec. 2.1 line 56).
    """

    root: Node

    @property
    def diversity_level(self) -> int:
        """Number of unique functionality nodes covered by this subtree.

        Computed as the count of nodes in the subtree EXCLUDING the subtree
        root when the root is the global tree root (the synthetic ``"domains"``
        node carries no functionality) or a domain node (a domain is a
        category, not a functionality, per Sec. 2.1 lines 52-54: a domain has
        children "denoting a possible API functionality"). Functionality nodes
        begin at depth >= 2 (root=0, domain=1).
        """
        nodes = self.root.walk()
        # Count only functionality nodes (depth >= 2); a domain-only subtree
        # has diversity_level 0 and yields an "easy, straightforward purpose"
        # API (Sec. 2.1 line 56).
        return sum(1 for n in nodes if n.depth >= 2)

    def functionality_nodes(self) -> list[Node]:
        """The unique functionality nodes (depth >= 2) in this subtree."""
        return [n for n in self.root.walk() if n.depth >= 2]


class ContextTree:
    """Hierarchical domain -> functionality tree (Alg-1 Speciation output).

    The tree has a single synthetic root (``"domains"``); each level-1 child is
    a **domain** (e.g. ``Entertainment``); deeper nodes are recursively-
    generated **functionalities** (Sec. 2.1 line 54). The depth and branching
    caps (``MAX_TREE_DEPTH`` / ``MAX_CHILDREN_PER_NODE``) are the termination
    guarantee for the recursive speciation expansion.
    """

    def __init__(self, root_name: str = "domains") -> None:
        self.root = Node(name=root_name, depth=0, parent=None)

    # -- mutation -----------------------------------------------------------

    def insert_domain(self, name: str) -> Node:
        """Get-or-create the level-1 domain node ``<root>/<name>``.

        Idempotent: returns the existing domain node if one with the same name
        is already present, so repeated speciation of overlapping documents
        merge into one domain rather than duplicating.
        """
        for child in self.root.children:
            if child.name == name:
                return child
        domain = Node(name=name, depth=1, parent=self.root)
        self.root.children.append(domain)
        return domain

    def add_functionality(self, parent: Node, name: str) -> Node | None:
        """Add a functionality child ``name`` under ``parent`` if expansion is allowed.

        Returns the new node on success, or ``None`` when ``can_expand(parent)``
        is False (the parent is at ``MAX_TREE_DEPTH`` below its domain or
        already has ``MAX_CHILDREN_PER_NODE`` children) or when a child with
        the same name already exists (dedupe -- Sec. 2.1 line 56 requires
        distinct functionalities).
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

        Enforces the two termination caps (Sec. 2.1 line 54, recursion
        ``[INFERRED]`` -- see plan Alg-1 Method hyperparameters):
        * the node's depth RELATIVE to its domain ancestor must be below
          ``MAX_TREE_DEPTH`` (a domain node is depth 1; functionalities may live
          at depths 2..``MAX_TREE_DEPTH``+1); and
        * the node must have fewer than ``MAX_CHILDREN_PER_NODE`` children.
        """
        # Locate the domain ancestor to compute depth-relative-to-domain.
        domain_depth = 1
        ancestor = node
        while ancestor.parent is not None and ancestor.parent is not self.root:
            ancestor = ancestor.parent
        if ancestor.parent is self.root:
            domain_depth = ancestor.depth
        depth_below_domain = node.depth - domain_depth
        if depth_below_domain >= MAX_TREE_DEPTH:
            return False
        if len(node.children) >= MAX_CHILDREN_PER_NODE:
            return False
        return True

    # -- sampling -----------------------------------------------------------

    def all_nodes(self) -> list[Node]:
        """Every node in the tree (root + all descendants), pre-order."""
        return self.root.walk()

    def sample_subtree(self, rng: random.Random) -> Subtree:
        """Sample a subtree by picking a root node uniformly over all nodes.

        Faithful default for the Sec. 2.1 line 56 "we sample a subtree"
        instruction (uniform-over-nodes root sampling yields both single-node
        and multi-node subtrees, matching the "easy, straightforward purpose"
        vs "more domain-specific and detailed capabilities" distinction).
        Documented in plan Alg-1 Method hyperparameters as ``[INFERRED,
        §2.1 line 56]``.
        """
        nodes = self.all_nodes()
        if not nodes:
            # The tree always has its root, so this branch is unreachable in
            # practice; kept only as a defensive guard.
            raise ValueError("Cannot sample a subtree from an empty tree")
        root = rng.choice(nodes)
        return Subtree(root=root)

    def unique_functionalities(self, subtree: Subtree) -> list[str]:
        """The unique functionality names (depth >= 2) covered by ``subtree``.

        Deduped while preserving discovery order; realizes "different APIs
        possess distinct functionalities" (Sec. 2.1 line 56).
        """
        seen: set[str] = set()
        names: list[str] = []
        for node in subtree.functionality_nodes():
            if node.name not in seen:
                seen.add(node.name)
                names.append(node.name)
        return names

    # -- (de)serialization --------------------------------------------------

    def to_json(self) -> dict:
        """Serialize the tree to a JSON-safe dict (consumed by ``api_pool_io``)."""
        return {"root": self.root.to_json()}

    @classmethod
    def from_json(cls, data: dict) -> "ContextTree":
        """Reconstruct a tree from :meth:`to_json`'s output."""
        root = Node.from_json(data["root"])
        tree = cls.__new__(cls)
        tree.root = root
        return tree
