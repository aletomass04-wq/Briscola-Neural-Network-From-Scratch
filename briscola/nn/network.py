import numpy as np
from nn.structure import Softmax,ReLU,Linear



class MLP():
    def __init__(self,input_dim,output_dim):
        m = input_dim
        k = output_dim
        self.layer_1 = Linear(m,256)
        self.relu_1 = ReLU()
        self.layer_2 = Linear(256,256)
        self.relu_2 = ReLU()
        self.layer_3 = Linear(256,k)
        self.Softmax = Softmax()
        self.t = 0


        for layer in [self.layer_1, self.layer_2, self.layer_3]:

            layer.mW = np.zeros_like(layer.W)
            layer.vW = np.zeros_like(layer.W)

            layer.mb = np.zeros_like(layer.b)
            layer.vb = np.zeros_like(layer.b)
    def forward(self,X,mask):

        self.layer_1.forward(X)
        self.A2 = self.relu_1.forward(self.layer_1.z)


        self.layer_2.forward(self.A2)
        self.A3 = self.relu_2.forward(self.layer_2.z)


        self.layer_3.forward(self.A3)
        action =  self.forward_result(mask)
        return  action
    def backward(self, nu,delta):
        self.delta3 = self.Softmax.backward(delta)
        self.delta3 = self.layer_3.backward(self.delta3)

        self.delta2= self.relu_2.backward(self.delta3)
        self.delta2 = self.layer_2.backward(self.delta2)

        self.delta1= self.relu_1.backward(self.delta2)
        self.delta1 = self.layer_1.backward(self.delta1)
        self.adam(nu)





    def forward_result(self,mask):
        self.layer_3.z[mask == 0] = -np.inf
        action = self.Softmax.forward(self.layer_3.z)
        return action

    def adam(self, nu):


        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        self.t += 1

        for layer in [self.layer_1, self.layer_2, self.layer_3]:

        # Primo momento: pesi
            layer.mW = beta1 * layer.mW + (1 - beta1) * layer.dW

        # Secondo momento: pesi
            layer.vW = beta2 * layer.vW + (1 - beta2) * layer.dW**2

        # Primo momento: bias
            layer.mb = beta1 * layer.mb + (1 - beta1) * layer.db

        # Secondo momento: bias
            layer.vb = beta2 * layer.vb + (1 - beta2) * layer.db**2

        # Bias correction: pesi
            mW_hat = layer.mW / (1 - beta1**self.t)
            vW_hat = layer.vW / (1 - beta2**self.t)

        # Bias correction: bias
            mb_hat = layer.mb / (1 - beta1**self.t)
            vb_hat = layer.vb / (1 - beta2**self.t)

        # Aggiornamento pesi
            layer.W -= nu * mW_hat / (np.sqrt(vW_hat) + epsilon)

        # Aggiornamento bias
            layer.b -= nu * mb_hat / (np.sqrt(vb_hat) + epsilon)


class Value_Net():
    def __init__(self,input_dim,output_dim = 1):
        m = input_dim
        k = output_dim
        self.layer_1 = Linear(m,128)
        self.relu_1 = ReLU()
        self.layer_2 = Linear(128,128)
        self.relu_2 = ReLU()
        self.layer_3 = Linear(128,k)

        self.t = 0

        for layer in [self.layer_1, self.layer_2, self.layer_3]:

            layer.mW = np.zeros_like(layer.W)
            layer.vW = np.zeros_like(layer.W)

            layer.mb = np.zeros_like(layer.b)
            layer.vb = np.zeros_like(layer.b)


    def forward(self,X):

        self.layer_1.forward(X)
        self.A2 = self.relu_1.forward(self.layer_1.z)


        self.layer_2.forward(self.A2)
        self.A3 = self.relu_2.forward(self.layer_2.z)


        self.layer_3.forward(self.A3)

        return  self.layer_3.z


    def backward(self, nu,delta):
        self.delta3 = self.layer_3.backward(delta)


        self.delta2= self.relu_2.backward(self.delta3)
        self.delta2 = self.layer_2.backward(self.delta2)

        self.delta1= self.relu_1.backward(self.delta2)
        self.delta1 = self.layer_1.backward(self.delta1)
        self.adam(nu)




    def adam(self, nu):


        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        self.t += 1

        for layer in [self.layer_1, self.layer_2, self.layer_3]:

        # Primo momento: pesi
            layer.mW = beta1 * layer.mW + (1 - beta1) * layer.dW

        # Secondo momento: pesi
            layer.vW = beta2 * layer.vW + (1 - beta2) * layer.dW**2

        # Primo momento: bias
            layer.mb = beta1 * layer.mb + (1 - beta1) * layer.db

        # Secondo momento: bias
            layer.vb = beta2 * layer.vb + (1 - beta2) * layer.db**2

        # Bias correction: pesi
            mW_hat = layer.mW / (1 - beta1**self.t)
            vW_hat = layer.vW / (1 - beta2**self.t)

        # Bias correction: bias
            mb_hat = layer.mb / (1 - beta1**self.t)
            vb_hat = layer.vb / (1 - beta2**self.t)

        # Aggiornamento pesi
            layer.W -= nu * mW_hat / (np.sqrt(vW_hat) + epsilon)

        # Aggiornamento bias
            layer.b -= nu * mb_hat / (np.sqrt(vb_hat) + epsilon)
