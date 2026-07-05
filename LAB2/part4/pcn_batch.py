"""
pcn_batch.py

Batch-update Perceptron, following the style of the pcn.py code from
Stephen Marsland's "Machine Learning: An Algorithmic Perspective"
(and the version available on stephenmonika.net).

In BATCH mode, the whole training set is passed through the network
in one go (a full matrix multiply), the errors for ALL points are
computed first, and only THEN is a single weight update applied
(using the sum/average of all the individual errors).
"""

import numpy as np


class pcn_batch:
    """ A basic (batch-update) Perceptron """

    def __init__(self, inputs, targets):
        # Set up network size
        if np.ndim(inputs) > 1:
            self.nIn = np.shape(inputs)[1]
        else:
            self.nIn = 1

        if np.ndim(targets) > 1:
            self.nOut = np.shape(targets)[1]
        else:
            self.nOut = 1

        self.nData = np.shape(inputs)[0]

        # Initialise network weights (small random values), +1 for the bias
        self.weights = np.random.rand(self.nIn + 1, self.nOut) * 0.1 - 0.05

    def pcnfwd(self, inputs):
        """ Run the network forward on a batch of inputs """
        outputs = np.dot(inputs, self.weights)
        # Threshold activation function
        return np.where(outputs > 0, 1, 0)

    def pcntrain(self, inputs, targets, eta, nIterations, verbose=False):
        """
        Train using BATCH updates:
        for each epoch ->
            1) compute activations for ALL data points
            2) compute the error for ALL data points
            3) apply ONE weight update based on the whole batch
        """
        # Add the bias input (a column of -1s) to the inputs
        inputs = np.concatenate((inputs, -np.ones((self.nData, 1))), axis=1)

        errors_per_epoch = []

        for n in range(nIterations):
            # Step 1 & 2: forward pass + error for the WHOLE dataset at once
            self.activations = self.pcnfwd(inputs)
            errors = self.activations - targets
            n_wrong = np.sum(np.any(errors != 0, axis=1)) if targets.ndim > 1 else np.sum(errors != 0)
            errors_per_epoch.append(n_wrong)

            if verbose:
                print(f"Epoch {n:3d}: {n_wrong} misclassified, weights={self.weights.ravel()}")

            # Step 3: ONE update using ALL the errors (batch gradient step)
            self.weights -= eta * np.dot(np.transpose(inputs), errors)

            if n_wrong == 0:
                break

        return self.weights, errors_per_epoch

    def confmat(self, inputs, targets):
        """ Confusion matrix / accuracy """
        inputs = np.concatenate((inputs, -np.ones((np.shape(inputs)[0], 1))), axis=1)
        outputs = np.dot(inputs, self.weights)
        outputs = np.where(outputs > 0, 1, 0)

        nClasses = np.shape(targets)[1] if np.ndim(targets) > 1 else 2
        if nClasses == 1:
            nClasses = 2

        acc = np.mean(outputs == targets)
        return acc
