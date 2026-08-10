"""Experiment harness for evaluating decision tree performance across training sizes."""

from helpers.data_loader import split_dataset
from algos.tree_builder import build_tree
from algos.classifier import classify

TRAINING_SIZES = [10, 20, 50, 80]
NUM_TRIALS = 10
ATTRIBUTES = [
    'Familiar Situation', 'In a hurry', 'Long Delay',
    'Safe Situation', 'Confident', 'Safety Critical Decision', 'Asked Before'
]
POSITIVE_LABEL = "Yes"


def _derive_seed(train_size: int, trial_index: int) -> int:
    """Return a deterministic seed from train_size and trial_index."""
    return train_size * 1000 + trial_index


def _evaluate_set(tree, examples: list) -> dict:
    """Compute accuracy, precision, and recall for a tree on a set of examples.

    Args:
        tree: The root DecisionNode of a trained decision tree.
        examples: List of Example objects to classify and evaluate.

    Returns:
        A dict with keys 'accuracy', 'precision', and 'recall', each a float
        in the range 0.0 to 1.0. Returns 0.0 for any metric whose denominator
        is zero.
    """
    if not examples:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0}

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    correct_predictions = 0

    for example in examples:
        predicted_label = classify(tree, example)
        actual_label = example.label

        if predicted_label == actual_label:
            correct_predictions += 1

        if predicted_label == POSITIVE_LABEL and actual_label == POSITIVE_LABEL:
            true_positives += 1
        elif predicted_label == POSITIVE_LABEL and actual_label != POSITIVE_LABEL:
            false_positives += 1
        elif predicted_label != POSITIVE_LABEL and actual_label == POSITIVE_LABEL:
            false_negatives += 1

    accuracy = correct_predictions / len(examples)

    precision_denominator = true_positives + false_positives
    precision = true_positives / precision_denominator if precision_denominator > 0 else 0.0

    recall_denominator = true_positives + false_negatives
    recall = true_positives / recall_denominator if recall_denominator > 0 else 0.0

    return {"accuracy": accuracy, "precision": precision, "recall": recall}


def report_trial_progress(train_size: int, trial_index: int) -> None:
    """Print a one-line progress message for the current trial."""
    print(f"Training size {train_size} | Trial {trial_index}/{NUM_TRIALS}")


def run_trial(all_examples: list, train_size: int, trial_index: int) -> dict:
    """Run one trial: split data, build a tree, and evaluate on train and test sets.

    Args:
        all_examples: Full list of Example objects to draw from.
        train_size: Number of examples to use for training.
        trial_index: 1-based trial number used to derive a reproducible seed.

    Returns:
        A dict with keys: train_size, trial, tree_size, train_accuracy,
        test_accuracy, train_precision, test_precision, train_recall, test_recall.
    """
    seed = _derive_seed(train_size, trial_index)
    train_examples, test_examples = split_dataset(all_examples, train_size, seed)
    tree = build_tree(train_examples, ATTRIBUTES[:], train_examples)

    train_metrics = _evaluate_set(tree, train_examples)
    test_metrics = _evaluate_set(tree, test_examples)

    return {
        "train_size": train_size,
        "trial": trial_index,
        "tree_size": tree.size(),
        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],
        "train_precision": train_metrics["precision"],
        "test_precision": test_metrics["precision"],
        "train_recall": train_metrics["recall"],
        "test_recall": test_metrics["recall"],
    }


def run_all_experiments(all_examples: list) -> list:
    """Run all trials for every training size and return the collected results.

    Iterates over TRAINING_SIZES (outer loop) and trial indices 1 through
    NUM_TRIALS (inner loop), printing progress before each trial.

    Args:
        all_examples: Full list of Example objects to use across all trials.

    Returns:
        A flat list of result dicts, one per trial, in the order they were run.
        Each dict matches the structure returned by run_trial.
    """
    results = []
    for train_size in TRAINING_SIZES:
        for trial_index in range(1, NUM_TRIALS + 1):
            report_trial_progress(train_size, trial_index)
            trial_result = run_trial(all_examples, train_size, trial_index)
            results.append(trial_result)
    return results
