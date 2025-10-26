import numpy as np
from Layers.BaseLayer import BaseLayer

class RectangleView(BaseLayer):
    def __init__(self, i_n, out_shape):
        
        tmp = out_shape[0] * out_shape[1] * out_shape[2]
        assert i_n == tmp, 'Wrong dimensions {} != {}'.format(i_n, tmp)
        
        self.n = int(np.sum(np.ones(i_n_shape)))
            
    def forward(self, x):
        return np.copy(x).reshape((x.shape[0], -1)).T
    
    def backward(self, sensitivity, lr):
        new_shape = (sensitivity.T.shape[0], self.i_n[0], self.i_n[1], self.i_n[2])
        
        sensitivity = sensitivity.T.reshape(new_shape)
        return sensitivity
    
    def get_type(self):
        return 'Flatten'
    
    def to_json(self):
        data = {'type': self.get_type(), 'input_shape': self.i_n}
        return data
    
    def describe(self):
        print('Layer = {}'.format(self.get_type()))
        print('Input shape = {}'.format(self.i_n))
        print('Resulting shape = {}'.format((self.n, 1)))
        print('\n=============================================\n')
        
        return {'n_params': 0}