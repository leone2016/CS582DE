"""
pcn_seq.py

Sequential (online / stochastic) update Perceptron.

Unlike the batch version, here the network looks at ONE training
example at a time, computes its output, and IMMEDIATELY updates the
weights before moving on to the next example. This is the classic
"mistake-driven" Perceptron learning rule used in the Perceptron
Convergence Theorem:

    w <- w + eta * (target - output) * x

An epoch = one full pass through all the (shuffled) training points,
with a weight update after every single point.
"""

import numpy as np


class pcn_seq:
    """ A basic sequential-update Perceptron """

    def __init__(self, inputs, targets):
        if np.ndim(inputs) > 1:
            self.nIn = np.shape(inputs)[1]
        else:
            self.nIn = 1

        if np.ndim(targets) > 1:
            self.nOut = np.shape(targets)[1]
        else:
            self.nOut = 1

        self.nData = np.shape(inputs)[0]

        # Same initialisation scheme as the batch version, for fairness
        self.weights = np.random.rand(self.nIn + 1, self.nOut) * 0.1 - 0.05

    def pcnfwd_single(self, x):
        """ Forward pass for a SINGLE input vector (already has bias term) """
        output = np.dot(x, self.weights)
        return np.where(output > 0, 1, 0)

    def pcntrain(self, inputs, targets, eta, nIterations, shuffle=True, verbose=False):
        """
        Train using SEQUENTIAL updates:
        for each epoch ->
            for each individual data point (optionally shuffled) ->
                1) compute activation for THIS ONE point
                2) compute error for THIS ONE point
                3) immediately update the weights using just this point
        """
        inputs = np.concatenate((inputs, -np.ones((self.nData, 1))), axis=1)

        errors_per_epoch = []

        for n in range(nIterations):
            order = np.arange(self.nData)
            if shuffle:
                np.random.shuffle(order)

            n_wrong_this_epoch = 0

            for i in order:
                x = inputs[i:i + 1, :]      # shape (1, nIn+1)
                t = targets[i:i + 1, :]     # shape (1, nOut)

                # Step 1: forward pass on just this one point
                activation = self.pcnfwd_single(x)

                # Step 2: error for just this one point
                error = activation - t
                if np.any(error != 0):
                    n_wrong_this_epoch += 1

                # Step 3: IMMEDIATE weight update using only this point
                self.weights -= eta * np.dot(np.transpose(x), error)

            errors_per_epoch.append(n_wrong_this_epoch)

            if verbose:
                print(f"Epoch {n:3d}: {n_wrong_this_epoch} misclassified, weights={self.weights.ravel()}")

            if n_wrong_this_epoch == 0:
                break

        return self.weights, errors_per_epoch

    def confmat(self, inputs, targets):
        inputs = np.concatenate((inputs, -np.ones((np.shape(inputs)[0], 1))), axis=1)
        outputs = np.dot(inputs, self.weights)
        outputs = np.where(outputs > 0, 1, 0)
        acc = np.mean(outputs == targets)
        return acc
