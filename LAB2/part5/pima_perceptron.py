"""
pima_perceptron.py

Runs the Perceptron (batch version, pcn_batch.py, from #4) on the
Pima Indians Diabetes dataset, following Section 3.4.4's recipe:

  1) Split into training and testing sets
  2) Train the Perceptron on the training set
  3) Evaluate on the held-out test set with a confusion matrix
  4) Also compare against the sequential-update version from #4

The book's own experiment with this dataset finds that a single-layer
Perceptron struggles to do much better than always guessing the
majority class, because the classes are not linearly separable in
this 8-dimensional feature space. We reproduce and check that finding.
"""

import numpy as np
from pcn_batch import pcn_batch
from pcn_seq import pcn_seq

np.random.seed(1)

inputs = np.load("pima_inputs_norm.npy")
targets = np.load("pima_targets.npy")

n = inputs.shape[0]
order = np.random.permutation(n)
inputs = inputs[order]
targets = targets[order]

# 70/30 train/test split, as suggested in the book
split = int(0.7 * n)
train_in, test_in = inputs[:split], inputs[split:]
train_t, test_t = targets[:split], targets[split:]

print(f"Training set: {train_in.shape[0]} points, Test set: {test_in.shape[0]} points")

baseline_acc = max(np.mean(test_t == 0), np.mean(test_t == 1))
print(f"Majority-class baseline accuracy on test set: {baseline_acc:.3f}\n")


def confusion_matrix(model_predict, inputs, targets):
    inputs_b = np.concatenate((inputs, -np.ones((inputs.shape[0], 1))), axis=1)
    preds = np.where(np.dot(inputs_b, model_predict) > 0, 1, 0)
    tp = np.sum((preds == 1) & (targets == 1))
    tn = np.sum((preds == 0) & (targets == 0))
    fp = np.sum((preds == 1) & (targets == 0))
    fn = np.sum((preds == 0) & (targets == 1))
    acc = (tp + tn) / len(targets)
    return acc, tp, tn, fp, fn


# --------------------------------------------------------------------
# Batch Perceptron
# --------------------------------------------------------------------
ETA = 0.1
N_EPOCHS = 200

np.random.seed(0)
pb = pcn_batch(train_in, train_t)
w_batch, errs_batch = pb.pcntrain(train_in, train_t, ETA, N_EPOCHS)
train_acc_b = pb.confmat(train_in, train_t)
acc_b, tp_b, tn_b, fp_b, fn_b = confusion_matrix(w_batch, test_in, test_t)

print("=" * 55)
print("BATCH PERCEPTRON")
print("=" * 55)
print(f"Epochs run:        {len(errs_batch)}")
print(f"Training accuracy: {train_acc_b:.3f}")
print(f"Test accuracy:     {acc_b:.3f}")
print("Confusion matrix (test set):")
print(f"                Predicted 0   Predicted 1")
print(f"  Actual 0      {tn_b:6d}        {fp_b:6d}")
print(f"  Actual 1      {fn_b:6d}        {tp_b:6d}")
print()

# --------------------------------------------------------------------
# Sequential Perceptron
# --------------------------------------------------------------------
np.random.seed(0)
ps = pcn_seq(train_in, train_t)
w_seq, errs_seq = ps.pcntrain(train_in, train_t, ETA, N_EPOCHS)
train_acc_s = ps.confmat(train_in, train_t)
acc_s, tp_s, tn_s, fp_s, fn_s = confusion_matrix(w_seq, test_in, test_t)

print("=" * 55)
print("SEQUENTIAL PERCEPTRON")
print("=" * 55)
print(f"Epochs run:        {len(errs_seq)}")
print(f"Training accuracy: {train_acc_s:.3f}")
print(f"Test accuracy:     {acc_s:.3f}")
print("Confusion matrix (test set):")
print(f"                Predicted 0   Predicted 1")
print(f"  Actual 0      {tn_s:6d}        {fp_s:6d}")
print(f"  Actual 1      {fn_s:6d}        {tp_s:6d}")
print()

# --------------------------------------------------------------------
# Plot training curves
# --------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ax.plot(np.array(errs_batch) / train_in.shape[0], "o-", markersize=3, label="Batch")
ax.plot(np.array(errs_seq) / train_in.shape[0], "s--", markersize=3, label="Sequential")
ax.axhline(1 - baseline_acc, color="gray", linestyle=":", label="Majority-class baseline error rate")
ax.set_xlabel("Epoch")
ax.set_ylabel("Training error rate")
ax.set_title("Perceptron training on Pima Indians Diabetes dataset")
ax.legend()
plt.tight_layout()
plt.savefig("pima_training_curve.png", dpi=150)
print("Saved pima_training_curve.png")
