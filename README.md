# CS 4701/5701 — Artificial Intelligence
## Project 4: Decision Trees

## Setup

```bash
python3 -m venv venv
source venv/bin/activate    # Mac/Linux
pip install -r requirements.txt
```

## Run

```bash
python3 app.py
```

**Goal:** Implement the learning decision tree algorithm to guide a robot on whether or not to ask for help from a human.

---

## Problem Description

The robot must decide whether to ask for help in a given situation:
- `yes` — ask for help
- `no` — don't ask for help (robot makes its own decision)

### Attributes (all binary)

| Attribute | Description |
|-----------|-------------|
| Familiar situation | The robot has seen this situation before |
| In a hurry | The robot's mission is time-critical (relates to whether it has time to request assistance) |
| Long delay | There is a long delay in getting help when requested |
| Safe situation | The current situation is generally safe |
| Confident | The robot is confident it knows the right decision |
| Safety critical decision | The decision affects a critical safety feature |
| Asked before | The robot has asked for help before in a similar situation |

---

## Data

100 examples provided in [`files/Problem4DecisionTreeData.CSV`](files/Problem4DecisionTreeData.CSV).

Reference: [https://www.saedsayad.com/decision_tree.htm](https://www.saedsayad.com/decision_tree.htm)

---

## Algorithm

Use the **information-based** approach (information gain / entropy) to build the decision tree, arranging splits by the attribute that supplies the most information at each node.

---

## Experiments

Split the data into a training set and a test set. Run separate experiments with different training set sizes:

| Training Set Size | Trials |
|-------------------|--------|
| 10 examples | 10+ trials (random subsets) |
| 20 examples | 10+ trials (random subsets) |
| 50 examples | 10+ trials (random subsets) |
| 80 examples | 10+ trials (random subsets) |

For each training set size, use a different randomly selected subset per trial. Measure performance on the remaining examples as the test set.

Generate a graph showing **test accuracy as a function of training set size**. Also record **tree size** per trial to analyze whether larger training sets produce larger, smaller, or similarly sized trees.

---

## Results Table

N = 10 trials per size. Mean ± standard deviation across trials. Precision/recall are on the
test set with `Yes` (ask for help) as the positive class.

| Training Set Size | Train Accuracy | Test Accuracy | Test Precision | Test Recall | Tree Size (nodes) |
|:-----------------:|----------------|---------------|----------------|-------------|:-----------------:|
| 10 | 1.000 ± 0.000 | 0.710 ± 0.172 | 0.755 ± 0.129 | 0.755 ± 0.251 | 7.0 ± 2.7 |
| 20 | 1.000 ± 0.000 | 0.804 ± 0.084 | 0.894 ± 0.071 | 0.763 ± 0.090 | 11.8 ± 2.5 |
| 50 | 1.000 ± 0.000 | 0.924 ± 0.069 | 0.922 ± 0.094 | 0.963 ± 0.055 | 19.0 ± 4.0 |
| 80 | 1.000 ± 0.000 | 0.935 ± 0.082 | 0.953 ± 0.102 | 0.938 ± 0.085 | 21.8 ± 2.5 |

Per-trial results for all 40 trials: [`outputs/results.csv`](outputs/results.csv).
Graphs: [`outputs/accuracy.png`](outputs/accuracy.png), [`outputs/tree_size.png`](outputs/tree_size.png).

---

## Analysis

This is a binary classification problem (`ask for help` / `don't ask for help`). Choose one or more of the following metrics and justify your choices:

- **Accuracy** — overall correct classifications
- **Precision** — of the times the robot decided to ask, how often was that the right call
- **Recall** — of the times asking was correct, how often did the robot ask

---

## Hand-In Requirements

All covered in `DecisionTrees - Write up.docx`:

- [x] **Abstract** — summary of what you did and the results
- [x] **Algorithm section**
  - How information gain was measured
  - How undefined cases were handled (if any)
  - How performance was measured and why
- [x] **Results table** (see above)
- [x] **Conclusions**
  - Strengths and weaknesses of the program
  - Improvements you would like to make
- [x] **AI usage section** — describe use of AI in coding and/or writing
- [x] **Code** — submitted directly or via repository link
