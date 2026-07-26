"""
pnoz_timeseries.py

Reproduces the time-series prediction experiment from Section 4.4.4
of Marsland's book, on the Palmerston North ozone dataset (PNOz.dat).

Steps (following the book almost exactly):
  1) Load PNOz.dat (year, day-of-year, ozone, SO2), 2855 daily readings
  2) Plot the raw ozone series (reproduce Fig 4.15)
  3) Normalise the ozone column (subtract mean, divide by max)
  4) Assemble input/target vectors using tau=2, k=3:
        y = x(t+tau) = f(x(t), x(t-tau), x(t-2*tau))
  5) Split into train / validation / test sets (book's slicing scheme)
  6) Train an MLP (linear output, sum-of-squares error) with early
     stopping on the validation set
  7) Plot predicted vs actual values on a chunk of the test data
     (reproduce Fig 4.16)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlp import MLP

np.random.seed(3)

# --------------------------------------------------------------------
# 1) Load the data
# --------------------------------------------------------------------
PNoz = np.loadtxt("PNOz.dat")
print("Shape of PNOz.dat:", PNoz.shape)  # should be (2855, 4)

# --------------------------------------------------------------------
# 2) Plot the raw ozone series (reproduce Fig 4.15)
# --------------------------------------------------------------------
plt.figure(figsize=(9, 5))
plt.plot(np.arange(np.shape(PNoz)[0]), PNoz[:, 2], '.', markersize=2)
plt.xlabel("Time (Days)")
plt.ylabel("Ozone (Dobson units)")
plt.title("Ozone layer thickness above Palmerston North, NZ (1996-2004)")
plt.tight_layout()
plt.savefig("fig_4_15_reproduction.png", dpi=150)
print("Saved fig_4_15_reproduction.png")

# --------------------------------------------------------------------
# 3) Normalise the ozone column, exactly as the book does
# --------------------------------------------------------------------
PNoz[:, 2] = PNoz[:, 2] - PNoz[:, 2].mean()
PNoz[:, 2] = PNoz[:, 2] / PNoz[:, 2].max()

# --------------------------------------------------------------------
# 4) Assemble input vectors with tau=2, k=3 (as in the book)
# --------------------------------------------------------------------
tau = 2
k = 3
lastPoint = np.shape(PNoz)[0] - tau * (k + 1)

inputs = np.zeros((lastPoint, k))
targets = np.zeros((lastPoint, 1))

for i in range(lastPoint):
    inputs[i, :] = PNoz[i:i + tau * k:tau, 2]
    targets[i] = PNoz[i + tau * (k + 1), 2]

print("Assembled inputs shape:", inputs.shape, " targets shape:", targets.shape)

# --------------------------------------------------------------------
# 5) Train / validation / test split (book's slicing scheme, Fig p.97)
#    - last 400 points reserved for test
#    - remaining points split into interleaved train/valid (even/odd)
# --------------------------------------------------------------------
test = inputs[-400:, :]
testtargets = targets[-400:]

train = inputs[:-400:2, :]
traintargets = targets[:-400:2]

valid = inputs[1:-400:2, :]
validtargets = targets[1:-400:2]

print(f"Train: {train.shape[0]} points | Valid: {valid.shape[0]} points | Test: {test.shape[0]} points")

# --------------------------------------------------------------------
# 6) Train the MLP: linear output layer, sum-of-squares error
# --------------------------------------------------------------------
net = MLP(train, traintargets, nhidden=6, outtype='linear', beta=1, momentum=0.9)
train_errs, valid_errs = net.mlptrain(
    train, traintargets, eta=0.4, niterations=5000,
    valid=valid, validtargets=validtargets,
    early_stop_patience=200, verbose=False
)

print(f"Training stopped after {len(train_errs)} epochs")

# --------------------------------------------------------------------
# Evaluate: sum-of-squares error on test set (no confusion matrix --
# this is a regression problem, as the book notes)
# --------------------------------------------------------------------
test_preds = net.mlpfwd(test)
test_sse = 0.5 * np.sum((test_preds - testtargets) ** 2)
test_mse = np.mean((test_preds - testtargets) ** 2)
print(f"Test set sum-of-squares error: {test_sse:.4f}")
print(f"Test set mean squared error:   {test_mse:.6f}")

naive_pred = test[:, -1:]  # naive persistence baseline: predict most recent known value
naive_mse = np.mean((naive_pred - testtargets) ** 2)
print(f"Naive persistence baseline MSE: {naive_mse:.6f}")
print(f"Target variance (predict-the-mean baseline MSE): {np.var(testtargets):.6f}")

# --------------------------------------------------------------------
# 7) Plot predictions vs targets for 400 points (reproduce Fig 4.16)
# --------------------------------------------------------------------
plt.figure(figsize=(9, 6))
plt.plot(test_preds, '.', color='black', markersize=3, label='Predictions')
plt.plot(testtargets, 'x', color='gray', markersize=4, label='Targets')
plt.xlabel("Time step (test set)")
plt.ylabel("Normalised ozone level")
plt.title(f"MLP time-series prediction of ozone data (k={k}, tau={tau})")
plt.legend()
plt.tight_layout()
plt.savefig("fig_4_16_reproduction.png", dpi=150)
print("Saved fig_4_16_reproduction.png")

# --------------------------------------------------------------------
# Bonus: training/validation error curves
# --------------------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.plot(train_errs, label="Training error (SSE)")
if valid_errs:
    epochs, verrs = zip(*valid_errs)
    plt.plot(epochs, verrs, label="Validation error (SSE)")
plt.xlabel("Epoch")
plt.ylabel("Sum-of-squares error")
plt.title("MLP training curve on ozone time-series")
plt.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
print("Saved training_curve.png")
