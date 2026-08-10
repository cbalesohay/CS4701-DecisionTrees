"""Core information-theoretic computations for decision tree learning."""

import math
from collections import Counter

POSITIVE_LABEL = "Yes"


def compute_entropy(examples: list) -> float:
    """Compute the Shannon entropy of the label distribution over a list of examples.

    Args:
        examples: List of Example objects whose labels are used to compute
                  the distribution.

    Returns:
        Shannon entropy in bits. Returns 0.0 for an empty list or a set
        containing only one distinct label.
    """
    if not examples:
        return 0.0

    total = len(examples)
    label_counts = Counter(example.label for example in examples)
    entropy = 0.0

    for count in label_counts.values():
        proportion = count / total
        entropy -= proportion * math.log2(proportion)

    return entropy


def compute_information_gain(examples: list, attribute: str) -> float:
    """Compute the information gain of splitting examples on a binary attribute.

    Information gain is the reduction in entropy achieved by splitting the
    dataset on the given attribute:

        IG = entropy(examples)
             - (|branch_1| / |examples|) * entropy(branch_1)
             - (|branch_0| / |examples|) * entropy(branch_0)

    where branch_1 contains examples whose attribute value is 1 and
    branch_0 contains those whose attribute value is 0.

    Args:
        examples: List of Example objects to evaluate.
        attribute: The attribute name to split on (must appear in each
                   Example's attributes dict with value 0 or 1).

    Returns:
        Information gain in bits. Returns 0.0 if examples is empty.
    """
    if not examples:
        return 0.0

    total = len(examples)
    parent_entropy = compute_entropy(examples)

    branch_1 = [ex for ex in examples if ex.attributes[attribute] == 1]
    branch_0 = [ex for ex in examples if ex.attributes[attribute] == 0]

    weighted_child_entropy = (
        (len(branch_1) / total) * compute_entropy(branch_1)
        + (len(branch_0) / total) * compute_entropy(branch_0)
    )

    return parent_entropy - weighted_child_entropy


def select_best_attribute(examples: list, remaining_attributes: list) -> "str | None":
    """Return the attribute with the highest information gain over the examples.

    Ties are broken in list order — the first attribute with the maximum
    gain is returned, making the selection deterministic.

    Args:
        examples: List of Example objects used to evaluate each attribute.
        remaining_attributes: Candidate attribute names to consider.

    Returns:
        The name of the attribute that maximises information gain, or None
        if remaining_attributes is empty.
    """
    if not remaining_attributes:
        return None

    best_attribute = None
    best_gain = -1.0

    for attribute in remaining_attributes:
        gain = compute_information_gain(examples, attribute)
        if gain > best_gain:
            best_gain = gain
            best_attribute = attribute

    return best_attribute


def majority_label(examples: list) -> str:
    """Return the label held by the majority of examples.

    Ties are broken in favour of POSITIVE_LABEL ("Yes").

    Args:
        examples: List of Example objects whose labels are tallied.

    Returns:
        The majority label string. Returns POSITIVE_LABEL when the list is
        empty or when positive and negative counts are equal.
    """
    label_counts = Counter(example.label for example in examples)
    positive_count = label_counts.get(POSITIVE_LABEL, 0)
    negative_count = sum(
        count for label, count in label_counts.items() if label != POSITIVE_LABEL
    )

    if positive_count >= negative_count:
        return POSITIVE_LABEL

    return max(
        (label for label in label_counts if label != POSITIVE_LABEL),
        key=lambda label: label_counts[label],
    )
