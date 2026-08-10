"""A node in a binary decision tree, either an internal split or a leaf prediction."""


class DecisionNode:
    """A node in a binary decision tree, either an internal split or a leaf prediction."""

    def __init__(
        self,
        attribute,
        prediction,
        branch_true,
        branch_false,
    ) -> None:
        """Initialize a DecisionNode.

        Args:
            attribute: The attribute name (str) to split on for internal nodes,
                       or None for leaf nodes.
            prediction: The predicted label (str, "Yes" or "No") for leaf nodes,
                        or None for internal nodes.
            branch_true: The child DecisionNode followed when the split attribute
                         value equals 1, or None for leaf nodes.
            branch_false: The child DecisionNode followed when the split attribute
                          value equals 0, or None for leaf nodes.
        """
        self.attribute = attribute
        self.prediction = prediction
        self.branch_true = branch_true
        self.branch_false = branch_false

    def is_leaf(self) -> bool:
        """Return True if this node holds a prediction rather than a split.

        Returns:
            True when this node is a leaf (prediction is set), False when it is
            an internal node (attribute is set).
        """
        return self.prediction is not None

    def size(self) -> int:
        """Return the total number of nodes in the subtree rooted at this node.

        Counts this node plus every descendant recursively.

        Returns:
            Integer count of nodes in the subtree, always at least 1.
        """
        if self.is_leaf():
            return 1

        true_size = self.branch_true.size() if self.branch_true is not None else 0
        false_size = self.branch_false.size() if self.branch_false is not None else 0
        return 1 + true_size + false_size
