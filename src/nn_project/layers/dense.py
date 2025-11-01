"""
Module contains implementation of a simple dense layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
from pydantic import Field
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from typing import Union, Any


class Dense(BaseLayer):
    """Class representing a simple layer in a neural network."""

    # basic parameters of the layer
    input_shape: int = Field(description="Shape of the input data", gt=0)
    name: LayerType = Field(default="Dense", frozen=True)
    n_neurons: int = Field(description="Number of neurons in the layer", gt=0)
    l1_param: float = Field(default=0.0, description="L1 regularization parameter")
    l2_param: float = Field(default=0.0, description="L2 regularization parameter")
    use_bias: bool = Field(default=True, description="Whether to use bias in the layer")

    # parameters of the layer
    matrix: np.ndarray = Field(default_factory=lambda: np.empty(0))
    bias: np.ndarray = Field(default_factory=lambda: np.empty(0))
    seed: int | None = Field(default=None, description="Seed to initialize parameters.")

    # initialize parameters after model is created
    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

        # validations
        if not isinstance(self.input_shape, int):
            raise ValueError("Input shape must be an integer for Dense layer.")
        if self.input_shape <= 0:
            raise ValueError("Input shape must be greater than 0.")
        if self.n_neurons <= 0:
            raise ValueError("Number of neurons must be greater than 0.")

        # initialization scale and seed of a randomizer
        scale = 1.0 / np.sqrt(self.input_shape)
        np.random.seed(seed=self.seed)

        # parameters of the layer, matrix      
        self.matrix = np.random.normal(
            size=(self.n_neurons, self.input_shape),
            loc=0.0,
            scale=scale,
        )

        # parameters of the layer, bias
        self.bias = np.random.normal(
            size=(self.n_neurons, 1),
            loc=0.0,
            scale=scale,
        )

        # adjust bias if it is required
        if not self.use_bias:
            self.bias = np.zeros((self.n_neurons, 1))


    def __call__(self, *args, **kwargs) -> np.ndarray:
        """Pass input data through the layer and return the result."""
        return self.forward(*args, **kwargs)
    

    def forward_check(self, x: np.ndarray, *args, **kwargs):
        # check that input data has exactly 3 dimensions
        if len(x.shape) != 3:
            raise ValueError(
                f"Input data must have exactly 3 dimensions: (batch_size, input_size, 1). Got {len(x.shape)} dimensions."
            )
        
        # check that the last dimension is 1
        if x.shape[2] != 1:
            raise ValueError(
                f"The last dimension of input data must be 1. Got {x.shape[2]}."
            )
        
        # check that the input size matches the layer's input shape
        if x.shape[1] != self.input_shape:
            raise ValueError(
                f"Input data size does not match the layer's input shape. "
                f"Expected {self.input_shape}, got {x.shape[1]}."
            )


    def backward_check(self, sensitivity: np.ndarray, *args, **kwargs):
        # check that sensitivity has exactly 3 dimensions
        if len(sensitivity.shape) != 3:
            raise ValueError(
                f"Sensitivity must have exactly 3 dimensions: (batch_size, output_size, 1). Got {len(sensitivity.shape)} dimensions."
            )
        
        # check that the last dimension is 1
        if sensitivity.shape[2] != 1:
            raise ValueError(
                f"The last dimension of sensitivity must be 1. Got {sensitivity.shape[2]}."
            )
        
        # check that the output size matches the layer's output shape
        if sensitivity.shape[1] != self.n_neurons:
            raise ValueError(
                f"Sensitivity size does not match the layer's output shape. "
                f"Expected {self.n_neurons}, got {sensitivity.shape[1]}."
            )


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Pass input data through the layer and return the result."""
        # check that input data shape matches the layer
        self.forward_check(x, *args, **kwargs)
        
        # create view for proper matrix multiplication
        matrix_viev = self.matrix.view().reshape(1, self.n_neurons, self.input_shape)
        bias_viev = self.bias.view().reshape(1, self.n_neurons, 1)

        # perform matrix multiplication and add bias
        return np.matmul(matrix_viev, x) + bias_viev


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Backward pass through the layer, calculating gradients and updating parameters."""
        # check that sensitivity shape matches the layer
        self.backward_check(sensitivity, *args, **kwargs)

        # reshape sensitivity for proper matrix multiplication
        matrix_viev = self.matrix.view().reshape(1, self.n_neurons, self.input_shape)
        matrix_viev = matrix_viev.transpose((0, 2, 1))
        
        # calculate sensitivity for the previous layer
        return np.matmul(matrix_viev, sensitivity)


    def update(self, sensitivity: np.ndarray, x: np.ndarray, lr: float, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # check that parameters are valid
        self.update_check(sensitivity, x, lr, *args, **kwargs)

        # check that update is necessary:
        if self.is_training:
            # create views for proper matrix multiplication
            x_view = x.view().transpose((0, 2, 1))
            sensitivity_view = sensitivity.view()

            # basic gradient
            d_matrix: np.ndarray = np.matmul(sensitivity_view, x_view)
            d_matrix = d_matrix.mean(axis=0)
            d_bias = sensitivity_view.mean(axis=0)
            

            # apply regularization
            d_matrix += (self.l1_param * np.sign(self.matrix) + self.l2_param * self.matrix)
            d_bias += (self.l1_param * np.sign(self.bias) + self.l2_param * self.bias)

            # update parameters
            self.matrix -= lr * d_matrix
            self.bias -= lr * d_bias
            
            ## remove bias if it is not used
            if not self.use_bias:
                self.bias = np.zeros((self.n_neurons, 1))


    @property
    def output_shape(self) -> int:
        """
        Returns the output shape of the layer.
        
        The output shape is determined by the number of neurons in the layer.
        """
        return self.n_neurons


    def to_json(self) -> dict[str, Any]:
        return self.model_dump()
    
    
    def clip(self, low, high):
        """Clip the parameters of the layer to the specified range."""
        # clip matrix
        if self.apply_clipping:
            self.matrix[self.matrix < low] = low
            self.matrix[self.matrix > high] = high


    def describe(self):
        """Returns a description of the layer."""
        print('\n=============================================\n')
        print('Layer = {}'.format(self.name))
        
        print('Number of input neurons = {}'.format(self.input_shape))
        print('Number of out neurons = {}'.format(self.n_neurons))
        
        print('Number of parameters = {}'.format(self.input_shape * self.n_neurons + self.n_neurons if self.use_bias else 0))
        
        print('L1 Regularization = {:.5f}'.format(self.l1_param))
        print('L2 Regularization = {:.5f}'.format(self.l2_param))
        print('\n=============================================\n')
