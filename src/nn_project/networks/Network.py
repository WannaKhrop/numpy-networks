import numpy as np
import time
import json

from Layers.BaseLayer import BaseLayer
from Network.Finalizer import NetworkFinalizer
from matplotlib import pyplot as plt

from Layers.SimpleLayer import Layer
from Layers.InputLayer import InputLayer
from Layers.Flatten import Flatten
from Layers.SimpleRNN import RecurrentLayer
from ConvLayer.Conv_2D import Conv2D
from ConvLayer.Poolers import MinPooler, MaxPooler, MeanPooler

class Network:
    
    def __init__(self, layers, final_activation='softmax', loss='LogLoss'):
        self.layers = layers
        self.finalizer = NetworkFinalizer(final_activation, loss)
        
    def describe(self):
        
        total = 0
        for layer in self.layers:
            dscr = layer.describe()
            total += dscr['n_params']
        
        print('Final activation = {}'.format(self.finalizer.activation))
        print('Loss = {}'.format(self.finalizer.loss))
        print('Total number of parameters {}'.format(total))

    def f_propagate(self, x_input):
        
        result = x_input
        for layer in self.layers:
            result = layer.forward(result)
            
        return self.finalizer.apply(result)
    
    def b_propagate(self, sensitivity, lr):
        
        ## back propagation over all layers      
        # for each layer we calculate derivatives and move sensetivities back
        for idx, layer in enumerate(self.layers[::-1]):
            sensitivity = layer.backward(sensitivity, lr)
            
        return sensitivity
            
    def run_learning(self, x, y, lr):

        # run forward propagation to predict
        predict = self.f_propagate(x)
        # calculate error rate
        learning_error = self.finalizer.calculate_loss(predict, y)
        # get initial sensetivities
        sensitivity = self.finalizer.grad(predict, y)
        # run backpropagation and update parameters
        self.b_propagate(sensitivity, lr)
        
        return learning_error
            
    def stochastic_fit(self, x, y, lr=0.01, batch_size=15, n_rounds=1_000):

        self.error_rate = {}
        counter = 0
        start_time = time.time()
        
        print('Progress:', end=' ')
        for i in range(n_rounds):
            
            indexes = np.random.choice(np.arange(x.shape[0]), size=batch_size, replace=False)
            
            x_check = x[indexes]
            y_check = y[indexes].T
            
            error = self.run_learning(x_check, y_check, lr)
            self.error_rate[i] = error
            
            if i > (n_rounds / 5) * counter:
                    print('{}%'.format((100 * counter) // 5), end=' ')
                    counter += 1
        
        print('100%')
        print('Time = {} sec'.format(round(time.time() - start_time, 2)))
        self.show_error()
                
    def fit(self, x, y, lr=0.01, batch_size=15, n_epoch=30):
        
        self.error_rate = {}
        
        for epoch in range(n_epoch):
            
            error = 0.0
            counter = 0
            start_time = time.time()
            
            print('Epoch #{}:'.format(epoch + 1), end=' ')
            for i in range(x.shape[0] // batch_size + (x.shape[0] % batch_size > 0)):
                
                idx_from = i * batch_size
                idx_to = min(x.shape[0], (i + 1) * batch_size)

                x_check = x[idx_from:idx_to]
                y_check = y[idx_from:idx_to].T
                
                error += self.run_learning(x_check, y_check, lr)
                
                if i * batch_size > (x.shape[0] / 5) * counter:
                    print('{}%'.format(round(100 * counter / 5)), end=' ')
                    counter += 1

            self.error_rate[epoch + 1] = error / (x.shape[0] // batch_size)
            print('100%')
            print('Time = {} sec'.format(round(time.time() - start_time, 2)))
        
        self.show_error()
        
    def get_loss_func(self):
        return self.finalizer.loss
           
    def predict(self, x, batch_size=250):
        
        out_shape = self.layers[-1].get_out_shape()
        out_shape = (x.shape[0], out_shape)
        
        predicts = np.zeros(out_shape, dtype=float)
        
        for i in range(x.shape[0] // batch_size + (x.shape[0] % batch_size > 0)):
            idx_from = i * batch_size
            idx_to = min(x.shape[0], (i + 1) * batch_size)
            
            results = self.f_propagate(x[idx_from:idx_to]).T
            predicts[idx_from:idx_to] = results
        
        return predicts
    
    def to_json(self):
        
        data = {}
        data['layers'] = [layer.to_json() for layer in self.layers]
        data['finalizer'] = self.finalizer.to_json()
        
        return data
    
    def clip(self, low, high):
        
        for layer in self.layers:
            layer.clip(low, high)
    
    def write_to_file(self, file_name='Network.json'):
        
        data = self.to_json()
        
        with open(file_name, "w") as outfile:
            json.dump(data, outfile)
            
        print('Network was saved in file {}'.format(file_name))
    
    @staticmethod
    def load_from_file(file_name):
        
        data = None
        # Opening JSON file
        with open(file_name, 'r') as openfile:
            data = json.load(openfile)
            
        layers = [Network.restore(layer) for layer in data['layers']]
        finalizer = data['finalizer']
        
        print('Network is loaded')
        
        return Network(layers, finalizer['activation'], finalizer['loss'])
        
    @staticmethod
    def restore(layer):
        
        restored_layer = None
        
        ## restore simple fully-connected layer
        if layer['type'] == 'Simple':
            restored_layer = Layer(n=layer['n_neurons'], i_n=layer['n_input_neurons'],
                                   activation=layer['activation'], l1_param=layer['l1_param'], l2_param=layer['l2_param'],
                                   matrix=np.array(layer['matrix']), bias=np.array(layer['bias']))
            
        ## restore input layer
        elif layer['type'] == 'Input':
            restored_layer = InputLayer(n=layer['n_neurons'], i_n_shape=layer['input_shape'])
            
        ## restore flatten layer
        elif layer['type'] == 'Flatten':
            restored_layer = Flatten(i_n_shape=layer['input_shape'])
        
        ## restore recurrent layer
        elif layer['type'] == 'Recurrent':
            restored_layer = RecurrentLayer(i_n=layer['n_input_neurons'], memo_n=layer['n_memory_neurons'], out_n=layer['n_out_neurons'], 
                                            memo_act=layer['memory_activation'], activation=layer['out_activation'], 
                                            l1_param=layer['l1_param'], l2_param=layer['l2_param'],
                                            input_matrix=np.array(layer['input_matrix']), 
                                            memory_matrix=np.array(layer['memory_matrix']), out_matrix=np.array(layer['out_matrix']), 
                                            memory_bias=np.array(layer['memory_bias']), out_bias=np.array(layer['out_bias']))
        
        ## restore convolution layer
        elif layer['type'] == 'Convolution':
            resotred_layer = Conv2D(n_kernel=layer['n_kernels'], k_shape=layer['kernel_shape'], i_n_shape=layer['n_input_shape'], 
                                     padding=layer['padding'], activation=layer['activation'], 
                                     l1_param=layer['l1_param'], l2_param=layer['l2_param'], 
                                     kernels=np.array(layer['kernels']), bias=np.array(layer['bias']))
        
        ## restore MAX-Poller
        elif layer['type'] == 'MAX_Pooler':
            restored_layer = MaxPooler(i_n_shape=layer['input_shape'], shape=layer['pooler_shape'])
        
        ## restore MIN-Poller
        elif layer['type'] == 'MIN_Pooler':
            restored_layer = MinPooler(i_n_shape=layer['input_shape'], shape=layer['pooler_shape'])
            
        ## restore MEAN-Poller            
        elif layer['type'] == 'MEAN_Pooler':
            restored_layer = MeanPooler(i_n_shape=layer['input_shape'], shape=layer['pooler_shape'])
                            
        return restored_layer