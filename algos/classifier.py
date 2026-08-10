"""Classifier that traverses a trained decision tree to predict a label for one example."""

from models.decision_node import DecisionNode
from models.example import Example


def classify(tree: DecisionNode, example: Example) -> str:
    """Traverse a decision tree to produce a label prediction for one example.

    Walks the tree from the root downward. At each internal node the attribute
    value on the example determines the next branch: a value of 1 follows
    ``branch_true`` and a value of 0 follows ``branch_false``. Traversal stops
    when a leaf node is reached and its stored prediction is returned.

    Args:
        tree: The root DecisionNode of a trained decision tree.
        example: The Example whose attributes will be evaluated during traversal.

    Returns:
        The predicted label string ("Yes" or "No") stored in the reached leaf node.
    """
    current_node = tree

    while not current_node.is_leaf():
        attribute_value = example.attributes[current_node.attribute]
        if attribute_value == 1:
            current_node = current_node.branch_true
        else:
            current_node = current_node.branch_false

    return current_node.prediction
