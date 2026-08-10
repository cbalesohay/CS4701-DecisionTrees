"""Utilities for loading and partitioning the decision tree dataset."""

import csv
import random

from models.example import Example

LABEL_COLUMN = "Decision"
DROP_COLUMN = "Example"


def load_examples(filepath: str) -> list:
    """Read a CSV file and return a list of Example objects.

    Each row becomes one Example. The 'Example' column (row index) is
    discarded. All remaining columns except 'Decision' are stored as
    integer attribute values. 'Decision' is stored as the string label.

    Args:
        filepath: Path to the CSV file to read.

    Returns:
        A list of Example objects in the order they appear in the file.
    """
    examples = []

    with open(filepath, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            attributes = {
                column: int(value)
                for column, value in row.items()
                if column != DROP_COLUMN and column != LABEL_COLUMN
            }
            label = row[LABEL_COLUMN]
            examples.append(Example(attributes=attributes, label=label))

    return examples


def split_dataset(examples: list, train_size: int, seed: int) -> tuple:
    """Randomly partition examples into a training set and a test set.

    Selects exactly train_size examples without replacement for training;
    all remaining examples form the test set.

    Args:
        examples: Full list of Example objects to partition.
        train_size: Number of examples to include in the training set.
        seed: Integer seed for the random number generator, ensuring
              reproducible splits.

    Returns:
        A tuple (train_examples, test_examples) where train_examples
        contains train_size items and test_examples contains the rest.
    """
    random.seed(seed)
    train_examples = random.sample(examples, train_size)
    train_set = set(id(example) for example in train_examples)
    test_examples = [
        example for example in examples if id(example) not in train_set
    ]
    return (train_examples, test_examples)
