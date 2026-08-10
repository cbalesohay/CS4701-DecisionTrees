"""Data model for a single training or test record."""


class Example:
    """Single labeled record with binary attribute values."""

    def __init__(self, attributes: dict, label: str) -> None:
        """Initialize an Example with attribute values and a class label.

        Args:
            attributes: Mapping from column name (str) to binary value (int 0 or 1).
            label: The class label for this record ("Yes" or "No").
        """
        self.attributes = attributes
        self.label = label
