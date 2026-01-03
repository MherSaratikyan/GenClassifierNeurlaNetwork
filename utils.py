from numpy import exp, array, random

def sigmoid(x):
    return 1 / (1 + exp(-x))

def deriv_sigmoid(x):
    return sigmoid(x) * (1 - sigmoid(x))

def mse(y_pred, y_true):
    return ((array(y_pred) - array(y_true)) ** 2).mean()