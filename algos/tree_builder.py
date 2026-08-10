"""Recursive ID3 decision tree builder using information gain."""

from models.decision_node import DecisionNode
from algos.entropy import select_best_attribute, majority_label


def build_tree(examples: list, attributes: list, parent_examples: list) -> DecisionNode:
    """Recursively build a decision tree using the ID3 algorithm with information gain.

    Handles three base cases in order before recursing:
      1. examples is empty: return a leaf predicting the majority label of parent_examples.
      2. All examples share the same label: return a leaf with that label.
      3. attributes is empty: return a leaf predicting the majority label of examples.

    In the recursive case the attribute with the highest information gain is
    selected, examples are partitioned on that attribute, and build_tree is
    called for each branch. The input attributes list is never mutated.

    Args:
        examples: Training examples available at this node.
        attributes: Candidate attribute names still available to split on.
        parent_examples: Training examples from the parent node, used to
                         determine the default prediction when examples is empty.

    Returns:
        A DecisionNode that is either a leaf (prediction set) or an internal
        split node (attribute set, both child branches populated).
    """
    # Base case 1: no examples — predict from parent distribution
    if not examples:
        return _make_leaf(majority_label(parent_examples))

    # Base case 2: all examples carry the same label — pure leaf
    if _all_same_label(examples):
        return _make_leaf(examples[0].label)

    # Base case 3: no attributes left — predict from current distribution
    if not attributes:
        return _make_leaf(majority_label(examples))

    # Recursive case: split on the best attribute
    best_attribute = select_best_attribute(examples, attributes)

    branch_true_examples = [
        example for example in examples if example.attributes[best_attribute] == 1
    ]
    branch_false_examples = [
        example for example in examples if example.attributes[best_attribute] == 0
    ]

    remaining_attributes = [attr for attr in attributes if attr != best_attribute]

    subtree_true = build_tree(branch_true_examples, remaining_attributes, examples)
    subtree_false = build_tree(branch_false_examples, remaining_attributes, examples)

    return DecisionNode(
        attribute=best_attribute,
        prediction=None,
        branch_true=subtree_true,
        branch_false=subtree_false,
    )


def _make_leaf(prediction: str) -> DecisionNode:
    """Construct and return a leaf DecisionNode with the given prediction."""
    return DecisionNode(
        attribute=None,
        prediction=prediction,
        branch_true=None,
        branch_false=None,
    )


def _all_same_label(examples: list) -> bool:
    """Return True if every example in the list carries the same label."""
    return len({example.label for example in examples}) == 1
