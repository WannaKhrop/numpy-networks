from Network.Network import Network
import numpy as np

class Generator(Network):
    
    def __init__(self, layers, final_activation='linear', loss=None):
        super().__init__(layers, final_activation, loss)
        self.i_n_shape = layers[0].get_input_shape()
    
    def generate(self, batch_size):
        
        size = (batch_size, self.i_n_shape)
        x = np.random.normal(loc=0.0, scale=10.0, size=size)
        
        return self.f_propagate(x).T
    
    def describe(self):
        
        print('Generator Network:')
        super().describe()