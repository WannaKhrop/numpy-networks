import numpy as np
from functions import get_func
from ConvLayer.PaddingTransformer import PaddingTransformer_2D
from ConvLayer.ConvTransformer import ConvTransformer_2D
from Layers.BaseLayer import BaseLayer

class Conv2D(BaseLayer):
    
    def __init__(self, n_kernel, k_shape, i_n_shape, padding='as_is', 
                 activation='linear', l1_param=0.0, l2_param=0.0, kernels=None, bias=None):
        
        # save constants
        self.k_shape = k_shape
        self.n_kernel = n_kernel
        self.i_n_shape = i_n_shape
        self.activ = get_func(activation)
        self.l1_param = l1_param
        self.l2_param = l2_param
        
        if (padding == 'as_is' and (k_shape[1] % 2 != 1 or k_shape[2] % 2 != 1)):
            raise Exception('The same size is possible only with odd kernel !!!')
            
        self.padding = ((k_shape[1] - 1) // 2, (k_shape[2] - 1) // 2) if padding == 'as_is' else padding
        
        scale = 1.0 / np.sqrt(k_shape[0] * k_shape[1] * k_shape[2])
        
        # init kernels and bias using normal distribution
        self.kernels = np.random.normal(size=(n_kernel, k_shape[0], k_shape[1], k_shape[2]), scale=scale) if kernels is None else kernels
        self.bias = np.random.normal(size=n_kernel) if bias is None else bias
        
        # calculate resulting shape
        h = i_n_shape[1] + 2 * self.padding[0] - k_shape[1] + 1
        w = i_n_shape[2] + 2 * self.padding[1] - k_shape[2] + 1
        self.out_shape = (n_kernel, h, w)
        
        # initialize all interesting transformers
        conv_transformer_shape = (i_n_shape[0], i_n_shape[1] + 2 * self.padding[0], i_n_shape[2] + 2 * self.padding[1])
        self.conv_transformer = ConvTransformer_2D(conv_transformer_shape, k_shape)

    def rotate(self, matrix):
        result = np.copy(matrix)
        result = result[:, :, ::-1, ::-1]
        return result
            
    def forward(self, x):
        self.input = np.copy(x)
        self.input = PaddingTransformer_2D.transform(self.input, self.padding)
        self.result = self.conv_transformer.frwd_conv(self.input, self.kernels, self.bias)
        self.result = self.activ.func(self.result)
        
        return np.copy(self.result)
    
    def backward(self, sensitivity, lr):
        
        self.sensitivity = np.copy(sensitivity)
        deriv_vect = self.activ.deriv(self.result)
        sensitivity = sensitivity * deriv_vect
            
        update_data = {}
        ## calculate gradient for kernel and bias
        update_data['d_kernel'], update_data['d_bias'] = self.conv_transformer.drvt_conv(self.input, sensitivity)
        update_data['d_kernel'] /= self.input.shape[0]
        update_data['d_bias'] /= self.input.shape[0]
        
        ## add regularization
        update_data['d_kernel'] += self.l1_param * np.sign(self.kernels) + self.l2_param * self.kernels
        update_data['d_bias'] += self.l1_param * np.sign(self.bias) + self.l2_param * self.bias
        
        
        # calculate sensitivity and cut off padded part
        sensitivity = self.conv_transformer.bprop_conv(
            PaddingTransformer_2D.transform(sensitivity, (self.k_shape[1] - 1, self.k_shape[2] - 1)), 
            self.rotate(self.kernels)
        )
        sensitivity = PaddingTransformer_2D.reversal_transform(sensitivity, self.padding)
        
        # free memory
        self.input, self.result = None, None
        self.update(update_data, lr)
        
        return sensitivity
        
    def update(self, data, lr):
        
        if data != None:
            self.kernels -= lr * data['d_kernel']
            self.bias -= lr * data['d_bias']
            
    def get_out_shape(self):
        return self.out_shape
    
    def get_type(self):
        return 'Convolution'
    
    def to_json(self):
        
        data = {'type': self.get_type(), 
                'kernel_shape': self.k_shape, 'n_input_shape': self.i_n_shape, 'n_kernels': self.n_kernel,
                'padding': self.padding, 'activation': self.activ.name, 'l1_param': self.l1_param, 'l2_param': self.l2_param,
                'kernels': self.kernels.tolist(), 'bias': self.bias.tolist()}
        
        return data
    
    def describe(self):
        
        n_params = self.n_kernels * (self.k_shape[0] * self.k_shape[1] * self.k_shape[2] + 1)
        
        print('Layer = {}'.format(self.get_type()))
        
        print('Number of kernels = {}'.format(self.n_kernel))
        print('Kernel shape = {}'.format(self.k_shape))
        print('Input shape = {}'.format(self.i_n_shape))
        print('Out shape = {}'.format(self.out_shape))
        
        print('Number of parameters = {}'.format(n_params))
        print('Activation function = {}'.format(self.activ.name))
        print('Padding = {}'.format(self.padding))
        
        print('L1 Regularization = {:.5f}'.format(self.l1_param))
        print('L2 Regularization = {:.5f}'.format(self.l2_param))
        print('\n=============================================\n')
        
        return {'n_params': n_params}