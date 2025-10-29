"""
Module contains implementation of a recurrent layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
from pydantic import Field
import numpy as np
from nn_project.base.BaseLayer import BaseLayer
from typing import Union, Any

class RecurrentLayer(BaseLayer):
    
    def __init__(self, i_n, memo_n, out_n, memo_act='leaky_relu', 
                 activation='linear', l1_param=0.0, l2_param=0.0,
                 input_matrix=None, memory_matrix=None, out_matrix=None, memory_bias=None, out_bias=None):
        
        # save shapes
        self.out_shape = out_n
        self.input_shape = i_n
        self.memory_shape = memo_n
        
        # save activations
        self.memory_activation = get_func(memo_act)
        self.out_activation = get_func(activation)
        
        # in case of own learning rate for a layer
        self.l1_param = l1_param
        self.l2_param = l2_param
        
        scale_memo = 1.0 / np.sqrt(memo_n)
        scale_in = 1.0 / np.sqrt(i_n)
        
        # parameters for input and for memory cells
        self.input_matrix = np.random.normal(size=(memo_n, i_n), scale=scale_in) if input_matrix is None else input_matrix
        self.memory_matrix = np.random.normal(size=(memo_n, memo_n), scale=scale_memo) if memory_matrix is None else memory_matrix
        self.memory_bias = np.random.normal(size=(memo_n, 1)) if memory_bias is None else memory_bias
        
        # parameters for memory cells
        self.out_matrix = np.random.normal(size=(out_n, memo_n), scale=scale_memo) if out_matrix is None else out_matrix
        self.out_bias = np.random.normal(size=(out_n, 1)) if out_bias is None else out_bias
        
    def get_type(self):
        return 'Recurrent'
        
    def forward(self, x):
        
        # get the last memory cell and construct the general input            
        self.input_list = []
        self.output_list = []
        self.memory_list = [np.zeros((self.memory_shape, 1), dtype=float)]
        
        for x_elem in x:
            # get memory cell from last iteration
            memo = np.copy(self.memory_list[-1])     
            
            # get the next memory cell
            memo = np.dot(self.memory_matrix, memo) + np.dot(self.input_matrix, x_elem) + self.memory_bias
            memo = self.memory_activation.func(memo)
            self.memory_list.append(np.copy(memo))
            self.input_list.append(np.copy(x_elem))
        
            # get output for this timestep
            out = self.out_activation.func(np.dot(self.out_matrix, memo) + self.out_bias)
            self.output_list.append(np.copy(out))
        
        return self.output_list
        
        
    def backward(self, sensitivities, lr):
        
        update_data = {'d_out_matrix': np.zeros(self.out_matrix.shape),
                       'd_out_bias': np.zeros(self.out_bias.shape),
                       'd_memory_matrix': np.zeros(self.memory_matrix.shape),
                       'd_input_matrix': np.zeros(self.input_matrix.shape),
                       'd_memory_bias': np.zeros(self.memory_bias.shape)}
        
        next_sensitivities = [] # for the next layer in bach propagation
        bptt_sensitivities_memory = [np.zeros((self.memory_shape, 1))] # for this BPTT step for memory
        
        for sensitivity, output, memo in zip(sensitivities[::-1], 
                                                     self.output_list[::-1], 
                                                     self.memory_list[::-1]):
            
            # get derivative from activation
            sensitivity = sensitivity * self.out_activation.deriv(output)
            
            # calculate update for output matrix + take regu;arization in consideration
            update_data['d_out_matrix'] += np.dot(sensitivity, memo.T)
            update_data['d_out_bias'] +=  np.sum(sensitivity, axis=1).reshape((-1, 1))
            
            
            # calculate sensitivities to update later memory matrix and for input matrix
            sensitivity = np.dot(self.out_matrix.T, sensitivity) + np.dot(self.memory_matrix.T, bptt_sensitivities_memory[-1])
            sensitivity = sensitivity * self.memory_activation.deriv(memo)
            bptt_sensitivities_memory.append(np.copy(sensitivity))
            
            # for return
            next_sensitivities.append(np.dot(self.input_matrix.T, sensitivity))
        
        ## add regularization for out matrix and out bias
        update_data['d_out_matrix'] += self.l1_param * np.sign(self.out_matrix) + self.l2_param * self.out_matrix
        update_data['d_out_bias'] += self.l1_param * np.sign(self.out_bias) + self.l2_param * self.out_bias
            
        # BPTT steps for this layer
        bptt_sensitivities_memory = bptt_sensitivities_memory[::-1]
        
        for sensitivity, memo, x_elem in zip(bptt_sensitivities_memory,
                                                self.memory_list,
                                                self.input_list):
            
            update_data['d_memory_matrix'] += np.dot(sensitivity, memo.T)
            update_data['d_input_matrix'] += np.dot(sensitivity, x_elem.T)
            update_data['d_memory_bias'] += sensitivity
            
        ## add regularization 
        update_data['d_memory_matrix'] += self.l1_param * np.sign(self.memory_matrix) + self.l2_param * self.memory_matrix
        update_data['d_input_matrix'] += self.l1_param * np.sign(self.input_matrix) + self.l2_param * self.input_matrix
        update_data['d_memory_bias'] += self.l1_param * np.sign(self.memory_bias) + self.l2_param * self.memory_bias
        
        self.update(update_data, lr)
        self.input_list, self.output_list, self.memory_list = None, None, None
        
        return next_sensitivities[::-1]
        
    def update(self, data, lr):
        
        if data != None:
            self.input_matrix -= lr * data['d_input_matrix']
            self.memory_matrix -= lr * data['d_memory_matrix']
            self.out_matrix -= lr * data['d_out_matrix']
            
            self.memory_bias -= lr * data['d_memory_bias']
            self.out_bias -= lr * data['d_out_bias']
            
    def get_out_shape(self):
        return self.out_shape
    
    def to_json(self):
        
        data = {'type': self.get_type(), 
                'n_out_neurons': self.out_shape, 'n_input_neurons': self.input_shape, 'n_memory_neurons': self.memory_shape,
                'memory_activation': self.memory_activation.name, 'out_activation': self.out_activation.name, 
                'l1_param': self.l1_param, 'l2_param': self.l2_param,
                'input_matrix': self.input_matrix.tolist(), 'memory_matrix': self.memory_matrix.tolist(), 
                'memory_bias': self.memory_bias.tolist(),
                'out_matrix': self.out_matrix.tolist(), 'out_bias': self.out_bias.tolist()}
        
        return data
    
    def describe(self):
        n_params  = (self.input_shape + self.memory_shape + self.out_shape + 1) * self.memory_shape + self.out_shape
        
        print('Layer = {}'.format(self.get_type()))
        
        print('Number of input neurons = {}'.format(self.input_shape))
        print('Number of memory neurons = {}'.format(self.memory_shape))
        print('Number of out neurons = {}'.format(self.out_shape))
        
        print('Number of parameters = {}'.format(n_params))
        print('Memory activation = {}'.format(self.memory_activation.name))
        print('Out activation = {}'.format(self.out_activation.name))
        
        print('L1 Regularization = {:.5f}'.format(self.l1_param))
        print('L2 Regularization = {:.5f}'.format(self.l2_param))
        print('\n=============================================\n')
        
        return {'n_params': n_params}