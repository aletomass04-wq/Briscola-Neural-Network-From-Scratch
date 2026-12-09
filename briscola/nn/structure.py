import numpy as np


class Softmax:
    def forward(self, z):
        z = z - z.max(axis=1, keepdims=True)
        E = np.exp(z)
        self.s = E / E.sum(axis=1, keepdims=True)
        return self.s

    def backward(self, delta):
        dot = np.sum(delta * self.s, axis=1, keepdims=True)
        return self.s * (delta - dot)

class ReLU:

    def forward(self,z):
        self.mask = z > 0
        return np.maximum(0,z)
    def backward(self,delta):
        return delta * self.mask



class Linear:

    def __init__(self,m,n,seed = None):
        rgn = np.random.default_rng(seed)
        self.W = rgn.normal(size=(m,n))*np.sqrt(2/m)
        self.b = np.zeros((1,n))
        self.dW = None
        self.db =None


    def forward(self,X):
        self.X = X
        self.z = np.dot(X,self.W) + self.b
        return self.z

    def backward(self,delta):
       delta_out = np.dot(delta,self.W.T)
       self.dW = np.dot(self.X.T,delta)
       self.db = delta.sum(axis = 0,keepdims = True)
       return delta_out



