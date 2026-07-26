"""
mlp.py

A standard Multi-Layer Perceptron implementation, following the design
used throughout Marsland's "Machine Learning: An Algorithmic Perspective"
(the mlp.py from Ch3 of the book's code):

  - one hidden layer, sigmoid activation
  - output layer can be 'linear', 'logistic', or 'softmax'
    (for time-series regression we use 'linear' outputs + sum-of-squares
    error, exactly as Section 4.4.4 specifies)
  - trained with standard backpropagation + momentum
  - includes early stopping using a held-out validation set
"""

import numpy as np


class MLP:
    def __init__(self, inputs, targets, nhidden, outtype='linear', beta=1, momentum=0.9):
        self.nin = np.shape(inputs)[1]
        self.nout = np.shape(targets)[1]
        self.ndata = np.shape(inputs)[0]
        self.nhidden = nhidden

        self.beta = beta
        self.momentum = momentum
        self.outtype = outtype

        # Initialise weights (small random values, scaled by fan-in)
        self.weights1 = (np.random.rand(self.nin + 1, self.nhidden) - 0.5) * 2 / np.sqrt(self.nin)
        self.weights2 = (np.random.rand(self.nhidden + 1, self.nout) - 0.5) * 2 / np.sqrt(self.nhidden)

    def _forward(self, inputs):
        hidden = np.dot(inputs, self.weights1)
        hidden = 1.0 / (1.0 + np.exp(-self.beta * hidden))
        hidden = np.concatenate((hidden, -np.ones((np.shape(inputs)[0], 1))), axis=1)

        outputs = np.dot(hidden, self.weights2)

        if self.outtype == 'linear':
            pass
        elif self.outtype == 'logistic':
            outputs = 1.0 / (1.0 + np.exp(-self.beta * outputs))
        elif self.outtype == 'softmax':
            normalisers = np.sum(np.exp(outputs), axis=1) * np.ones((1, np.shape(outputs)[0]))
            outputs = np.transpose(np.transpose(np.exp(outputs)) / normalisers)
        else:
            raise ValueError("outtype must be linear, logistic, or softmax")

        return hidden, outputs

    def mlptrain(self, inputs, targets, eta, niterations,
                 valid=None, validtargets=None, early_stop_patience=100, verbose=False):
        """ Train with backprop + momentum. If validation data is given,
        use early stopping: track validation error each 'check' epochs
        and stop once it hasn't improved for `early_stop_patience` checks. """

        inputs_b = np.concatenate((inputs, -np.ones((self.ndata, 1))), axis=1)

        updatew1 = np.zeros(np.shape(self.weights1))
        updatew2 = np.zeros(np.shape(self.weights2))

        train_errors = []
        valid_errors = []
        best_val_error = np.inf
        best_weights = (self.weights1.copy(), self.weights2.copy())
        checks_since_improve = 0
        check_every = 10

        for n in range(niterations):
            hidden, outputs = self._forward(inputs_b)

            error = 0.5 * np.sum((outputs - targets) ** 2)
            train_errors.append(error)

            if self.outtype == 'linear':
                deltao = (outputs - targets) / self.ndata
            elif self.outtype == 'logistic':
                deltao = self.beta * (outputs - targets) * outputs * (1.0 - outputs)
            elif self.outtype == 'softmax':
                deltao = (outputs - targets) * (outputs * (-outputs) + outputs) / self.ndata

            deltah = hidden * self.beta * (1.0 - hidden) * (np.dot(deltao, np.transpose(self.weights2)))

            updatew1 = eta * (np.dot(np.transpose(inputs_b), deltah[:, :-1])) + self.momentum * updatew1
            updatew2 = eta * (np.dot(np.transpose(hidden), deltao)) + self.momentum * updatew2

            self.weights1 -= updatew1
            self.weights2 -= updatew2

            if valid is not None and n % check_every == 0:
                _, val_out = self._forward(np.concatenate((valid, -np.ones((valid.shape[0], 1))), axis=1))
                val_error = 0.5 * np.sum((val_out - validtargets) ** 2)
                valid_errors.append((n, val_error))

                if val_error < best_val_error - 1e-6:
                    best_val_error = val_error
                    best_weights = (self.weights1.copy(), self.weights2.copy())
                    checks_since_improve = 0
                else:
                    checks_since_improve += 1

                if verbose:
                    print(f"Epoch {n:5d}: train error {error:.5f}, valid error {val_error:.5f}")

                if checks_since_improve > early_stop_patience:
                    if verbose:
                        print(f"Early stopping at epoch {n}")
                    break

        if valid is not None:
            self.weights1, self.weights2 = best_weights

        return train_errors, valid_errors

    def mlpfwd(self, inputs):
        inputs_b = np.concatenate((inputs, -np.ones((inputs.shape[0], 1))), axis=1)
        _, outputs = self._forward(inputs_b)
        return outputs
