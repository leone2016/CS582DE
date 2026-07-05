"""
pima_explore.py

Section 3.4.4 (Marsland, "Machine Learning: An Algorithmic Perspective")
walks through applying the Perceptron to the Pima Indians Diabetes
dataset. This script:

  1) Loads the raw data
  2) Prints basic statistics (as the book suggests, to spot scaling issues)
  3) Plots several of the 8 input features against each other / against
     the class label, to visualise how (poorly) separable the classes are
  4) Normalises the data (each column to zero mean / unit variance),
     which the book stresses is essential for the Perceptron to work at
     all on this dataset, since the raw features have wildly different
     scales (e.g. "number of pregnancies" 0-17 vs "diabetes pedigree
     function" 0.08-2.4)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = ["NumPregnant", "PlasmaGlucose", "BloodPressure", "SkinThickness",
        "SerumInsulin", "BMI", "DiabetesPedigree", "Age", "Class"]

data = np.loadtxt("pima.csv", delimiter=",")

print("Shape of raw data:", data.shape)
print()
print(f"{'Feature':18s} {'min':>8s} {'max':>8s} {'mean':>8s} {'std':>8s}")
for i, name in enumerate(COLS):
    col = data[:, i]
    print(f"{name:18s} {col.min():8.2f} {col.max():8.2f} {col.mean():8.2f} {col.std():8.2f}")

n_pos = int(np.sum(data[:, -1] == 1))
n_neg = int(np.sum(data[:, -1] == 0))
print(f"\nClass balance: {n_neg} negative (no diabetes), {n_pos} positive (diabetes) "
      f"out of {data.shape[0]} total ({100*n_pos/data.shape[0]:.1f}% positive)")

# --------------------------------------------------------------------
# Plot 1: raw feature scales (boxplot) -- shows why normalisation matters
# --------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].boxplot([data[:, i] for i in range(8)], labels=COLS[:8])
axes[0].set_title("Raw feature scales (before normalisation)")
axes[0].tick_params(axis='x', rotation=45)
axes[0].set_ylabel("Value")

# --------------------------------------------------------------------
# Plot 2: two of the more informative features, coloured by class
# (Plasma glucose concentration and BMI, per the book's discussion
#  that glucose is one of the more predictive single features)
# --------------------------------------------------------------------
pos = data[data[:, -1] == 1]
neg = data[data[:, -1] == 0]

axes[1].scatter(neg[:, 1], neg[:, 5], c="tab:blue", alpha=0.5, label="No diabetes (0)")
axes[1].scatter(pos[:, 1], pos[:, 5], c="tab:red", alpha=0.5, label="Diabetes (1)")
axes[1].set_xlabel("Plasma glucose concentration")
axes[1].set_ylabel("BMI")
axes[1].set_title("Glucose vs BMI, coloured by class")
axes[1].legend()

plt.tight_layout()
plt.savefig("pima_data_overview.png", dpi=150)
print("\nSaved pima_data_overview.png")

# --------------------------------------------------------------------
# Normalise the input features (z-score), as the book recommends,
# and save to disk for the perceptron training script to reuse.
# --------------------------------------------------------------------
inputs = data[:, :8]
targets = data[:, 8:9]

inputs_norm = (inputs - inputs.mean(axis=0)) / inputs.std(axis=0)

np.save("pima_inputs_norm.npy", inputs_norm)
np.save("pima_targets.npy", targets)
print("Saved normalised inputs/targets as .npy files for training script")
