from network import NeuralNetwork
from numpy import array

data = array(
    [[-8, -1],
    [19, 6],
    [11, 4],
    [-21, -6]]
)

y_trues = array([
    1, 
    0, 
    0, 
    1
])

network = NeuralNetwork()
network.train(data, y_trues)

mher = array([4, 1])
print(f"Mher {network.feedforward(mher)}")