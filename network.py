from numpy import array, dot, random
from utils import sigmoid, deriv_sigmoid
from neuron import Neuron

class NeuralNetwork:
    def __init__(self):
        self.hidden = [Neuron([random.normal(), random.normal()], random.normal()) for _ in range(2)]
        self.out = Neuron([random.normal(), random.normal()], random.normal())

    def feedforward(self, input):
        hidden_out = [self.hidden[i].feedforward(input) for i in range(len(self.hidden))]
        return self.out.feedforward(hidden_out)
    
    def train(self, data, y_trues):
        learn_rate = 0.1
        epochs = 1000

        for _ in range(epochs):
            for x, y_true in zip(data, y_trues):
                #Neuron h1
                w11 = self.hidden[0].w[0]
                w12 = self.hidden[0].w[1]
                b1 = self.hidden[0].b

                sum_h1 = dot(array(self.hidden[0].w), array(x)) + self.hidden[0].b
                h1 = sigmoid(sum_h1)

                #Neuron h2
                w21 = self.hidden[1].w[0]
                w22 = self.hidden[1].w[1]
                b2 = self.hidden[1].b

                sum_h2 = dot(array(self.hidden[1].w), array(x)) + self.hidden[1].b
                h2 = sigmoid(sum_h2)

                #Neuron o
                wo1 = self.out.w[0]
                wo2 = self.out.w[1]
                bo = self.out.b

                sum_o = dot(array(self.out.w), array([h1, h2])) + self.out.b
                ypred = sigmoid(sum_o)

                d_L_d_ypred = -2 * (y_true - ypred)

                #Output neuron

                d_ypred_d_wo1 = h1 * deriv_sigmoid(sum_h1)
                d_ypred_d_wo2 = h2 * deriv_sigmoid(sum_h2)
                d_ypred_d_bo = deriv_sigmoid(sum_o)

                d_ypred_d_h1 = wo1 * deriv_sigmoid(sum_o)
                d_ypred_d_h2 = wo2 * deriv_sigmoid(sum_o)

                #Neuron h1
                d_h1_d_w11 = w11 * deriv_sigmoid(sum_h1)
                d_h1_dw12 = w12 * deriv_sigmoid(sum_h1)
                d_h1_d_b1 = b1 * deriv_sigmoid(sum_h1)

                #Neuron h2
                d_h2_d_w21 = w12 * deriv_sigmoid(sum_h2)
                d_h2_d_w22 = w22 * deriv_sigmoid(sum_h2)
                d_h2_d_b2 = b2 * deriv_sigmoid(sum_h2)

                #Updating weights and biases
                #Hidden layer neuron 1
                self.hidden[0].w[0] = w11 - learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w11
                self.hidden[0].w[1] = w12 - learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_dw12
                self.hidden[0].b = b1 - learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                #Hidden layer neuron 2
                self.hidden[1].w[0] = w11 - learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w21
                self.hidden[1].w[1] = w12 - learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w22
                self.hidden[1].b = b1 - learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                #Output layer neuron
                self.out.w[0] = wo1 - learn_rate * d_L_d_ypred * d_ypred_d_wo1
                self.out.w[1] = wo2 - learn_rate * d_L_d_ypred * d_ypred_d_wo2
                self.out.b = bo - learn_rate * d_ypred_d_bo
