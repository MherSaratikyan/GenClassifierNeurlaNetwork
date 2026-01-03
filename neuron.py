from utils import sigmoid
from numpy import dot, array

class Neuron:
    def __init__(self, weights, bias):
        self.w = weights
        self.b = bias
        pass

    def feedforward(self, x):
        return sigmoid(dot(array(x), array(self.w)) + self.b)