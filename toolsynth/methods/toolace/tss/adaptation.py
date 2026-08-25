"""TSS Step S2 -- Adaptation: sample a subtree for one new API.

Port of the legacy ``ToolACE/src/toolace/tss/adaptation.py``. Realizes the
**Adaptation** step of Alg-1 (paper.md Sec. 2.1 line 56):
"we sample a subtree and obtain unique functionalities from the API context
tree for each individual API, so that different APIs possess distinct
functionalities. For example, some APIs may cover more nodes, thereby
acquiring more domain-specific and detailed capabilities. Whereas some APIs
may only include a single node from the context tree, focusing on an easy,
straightforward purpose".

The faithful subtree-sampling distribution (plan Alg-1 Method hyperparameters,
``[INFERRED, §2.1 line 56]``) is **uniform over tree nodes**: pick a root node
uniformly at random from every node in the :class:`ContextTree`, then take the
subtree rooted at that node. This yields both single-node (small, "easy,
straightforward purpose") and multi-node (large, "domain-specific and
detailed") subtrees, matching the Sec. 2.1 line 56 distinction.

UNIFICATION CHANGE: the tree implementation is the canonical
:class:`toolsynth.generation.context_tree.ContextTree` (this file keeps only
the method-facing wrapper; ``tree.sample_subtree`` IS the ported sampler).

Ties to: ``§2 / Alg-1`` (Adaptation step). No external package -- stdlib
``random`` only.
"""

from __future__ import annotations

import random

from toolsynth.generation.context_tree import ContextTree, Subtree


def sample_adaptation(tree: ContextTree, rng: random.Random) -> Subtree:
    """Sample one subtree from ``tree`` (TSS Step S2).

    The subtree's :attr:`Subtree.diversity_level` (number of functionality
    nodes it spans) is the diversity level Alg-1 passes into the evolution
    prompt at Step S3.2; its functionality nodes drive the "distinct
    functionalities" requirement of Sec. 2.1 line 56.
    """
    return tree.sample_subtree(rng)


__all__ = ["sample_adaptation"]
