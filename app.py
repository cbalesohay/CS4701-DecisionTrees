import os
from helpers.data_loader import load_examples
from helpers.experiment import run_all_experiments
from helpers.reporter import (
    print_results_table,
    save_results_csv,
    save_accuracy_graph,
    save_tree_size_graph,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), 'files', 'Problem4DecisionTreeData.CSV')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')


def main():
    """Run the full decision tree experiment pipeline and save all outputs."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    examples = load_examples(DATA_PATH)

    print("Running experiments...")
    results = run_all_experiments(examples)

    print()
    print_results_table(results)

    save_results_csv(results, os.path.join(OUTPUT_DIR, 'results.csv'))
    save_accuracy_graph(results, os.path.join(OUTPUT_DIR, 'accuracy.png'))
    save_tree_size_graph(results, os.path.join(OUTPUT_DIR, 'tree_size.png'))

    print("Done. Outputs saved to outputs/")


if __name__ == "__main__":
    main()
