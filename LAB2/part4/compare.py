"""
compare.py

Compares the BATCH perceptron (pcn_batch.py) against the SEQUENTIAL
perceptron (pcn_seq.py) on two datasets:

  1) The OR logic function (small, exactly linearly separable, 4 points)
  2) A larger, noisy, linearly separable 2D dataset (200 points)

For each dataset and each version of the algorithm we record:
  - number of epochs needed to reach zero training errors (or the cap)
  - final training accuracy
  - final learned weights
"""

import numpy as np
from pcn_batch import pcn_batch
from pcn_seq import pcn_seq

np.random.seed(42)

ETA = 0.01
MAX_EPOCHS = 100


def run_experiment(name, inputs, targets):
    print("=" * 60)
    print(f"Dataset: {name}   ({inputs.shape[0]} points, {inputs.shape[1]} features)")
    print("=" * 60)

    n = inputs.shape[0]

    # ---- Batch version ----
    np.random.seed(0)  # same initial weights for a fair comparison
    pb = pcn_batch(inputs, targets)
    w0 = pb.weights.copy()
    w_batch, errs_batch = pb.pcntrain(inputs, targets, ETA, MAX_EPOCHS)
    acc_batch = pb.confmat(inputs, targets)
    # 1 weight update per epoch in batch mode
    updates_batch = len(errs_batch)

    # ---- Sequential version ----
    np.random.seed(0)  # identical starting weights
    ps = pcn_seq(inputs, targets)
    ps.weights = w0.copy()  # force identical initial weights
    w_seq, errs_seq = ps.pcntrain(inputs, targets, ETA, MAX_EPOCHS, shuffle=True)
    acc_seq = ps.confmat(inputs, targets)
    # n weight updates per epoch in sequential mode (one per data point)
    updates_seq = len(errs_seq) * n

    print(f"Initial weights (shared):        {w0.ravel()}")
    print()
    print(f"BATCH      -> epochs: {len(errs_batch):3d}  | weight updates: {updates_batch:4d} "
          f"| final train acc: {acc_batch:.3f} | final weights: {w_batch.ravel()}")
    print(f"             errors per epoch: {errs_batch}")
    print()
    print(f"SEQUENTIAL -> epochs: {len(errs_seq):3d}  | weight updates: {updates_seq:4d} "
          f"| final train acc: {acc_seq:.3f} | final weights: {w_seq.ravel()}")
    print(f"             errors per epoch: {errs_seq}")
    print()

    return errs_batch, errs_seq


# --------------------------------------------------------------------
# Dataset 1: OR logic gate (linearly separable, 4 points)
# --------------------------------------------------------------------
or_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
or_targets = np.array([[0], [1], [1], [1]])

errs_batch_or, errs_seq_or = run_experiment("OR gate", or_inputs, or_targets)


# --------------------------------------------------------------------
# Dataset 2: larger noisy, linearly separable 2D dataset (200 points)
# --------------------------------------------------------------------
n_per_class = 100
class0 = np.random.randn(n_per_class, 2) * 0.9 + np.array([1.0, 1.0])
class1 = np.random.randn(n_per_class, 2) * 0.9 + np.array([-1.0, -1.0])

big_inputs = np.vstack([class0, class1])
big_targets = np.vstack([np.zeros((n_per_class, 1)), np.ones((n_per_class, 1))])

# Shuffle rows so classes are interleaved (order matters for the sequential version)
perm = np.random.permutation(big_inputs.shape[0])
big_inputs = big_inputs[perm]
big_targets = big_targets[perm]

errs_batch_big, errs_seq_big = run_experiment("Overlapping (non-separable) 2-class blob data", big_inputs, big_targets)


# --------------------------------------------------------------------
# Dataset 3: larger, CLEANLY separable 2D dataset (200 points)
# --------------------------------------------------------------------
class0s = np.random.randn(n_per_class, 2) * 0.5 + np.array([2.0, 2.0])
class1s = np.random.randn(n_per_class, 2) * 0.5 + np.array([-2.0, -2.0])

sep_inputs = np.vstack([class0s, class1s])
sep_targets = np.vstack([np.zeros((n_per_class, 1)), np.ones((n_per_class, 1))])

perm2 = np.random.permutation(sep_inputs.shape[0])
sep_inputs = sep_inputs[perm2]
sep_targets = sep_targets[perm2]

errs_batch_sep, errs_seq_sep = run_experiment("Cleanly separable 2-class blob data", sep_inputs, sep_targets)


# --------------------------------------------------------------------
# Plot: errors per epoch for batch vs sequential, on all three datasets
# --------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(errs_batch_or, "o-", label="Batch")
axes[0].plot(errs_seq_or, "s--", label="Sequential")
axes[0].set_title("OR gate")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("# misclassified")
axes[0].legend()

axes[1].plot(errs_batch_big, "o-", label="Batch", markersize=3)
axes[1].plot(errs_seq_big, "s--", label="Sequential", markersize=3)
axes[1].set_title("Overlapping (non-separable) data")
axes[1].set_xlabel("Epoch")
axes[1].legend()

axes[2].plot(errs_batch_sep, "o-", label="Batch", markersize=3)
axes[2].plot(errs_seq_sep, "s--", label="Sequential", markersize=3)
axes[2].set_title("Cleanly separable data")
axes[2].set_xlabel("Epoch")
axes[2].legend()

plt.tight_layout()
plt.savefig("/home/claude/perceptron/batch_vs_sequential.png", dpi=150)
print("Saved plot to batch_vs_sequential.png")
