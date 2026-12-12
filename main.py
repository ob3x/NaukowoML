import numpy as np


class Perceptron:
    def __init__(self, num_weights: int):
        self.weights = np.arange(num_weights)
        self.bias = float(0)
        self.func = None

    def forward_pass(self, x: np.array):
        return self.func(x.dot(self.weights) + self.bias)

    def backward(self):
        return None

    def loss(self, X, Y):
        Y_pred = []

        for x in X:
            Y_pred.append(self.forward_pass(x))

        loss_vec = np.array(Y_pred)-Y

        return 0.5*loss_vec.dot(loss_vec)
