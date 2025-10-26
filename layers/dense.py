"""
Module contains implementation of a simple dense layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
from pydantic import Field
import numpy as np
from base.layer import BaseLayer, LayerType
from typing import Union, Any


class Dense(BaseLayer):
    """Class representing a simple layer in a neural network."""

    # basic parameters of the layer
    name: LayerType = Field(default="Dense", frozen=True)
    n_neurons: int = Field(description="Number of neurons in the layer", gt=0)
    l1_param: float = Field(default=0.0, description="L1 regularization parameter")
    l2_param: float = Field(default=0.0, description="L2 regularization parameter")
    use_bias: bool = Field(default=True, description="Whether to use bias in the layer")

    # parameters of the layer
    matrix: np.ndarray = Field(default_factory=lambda: np.empty(0))
    bias: np.ndarray = Field(default_factory=lambda: np.empty(0))
    seed: Union[int, None] = Field(default=None, description="Seed to initialize parameters.")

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


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Pass input data through the layer and return the result."""
        # check that input data shape matches the layer's input shape
        if x.shape[0] != self.input_shape:
            raise ValueError(
                f"Input data shape does not match the layer's input shape. "
                f"Expected {self.input_shape}, got {x.shape[0]}."
            )
        
        # caclulate output
        return np.dot(self.matrix, x) + self.bias


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Backward pass through the layer, calculating gradients and updating parameters."""
        # check that sensitivity shape matches the layer's output shape
        if sensitivity.shape[0] != self.n_neurons:
            raise ValueError(
                f"Sensitivity shape does not match the layer's output shape. "
                f"Expected {self.n_neurons}, got {sensitivity.shape[0]}."
            )
        
        # calculate sensitivity for the previous layer
        return np.dot(self.matrix.T, sensitivity)


    def update(self, sensitivity: np.ndarray, x: np.ndarray, lr: float, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # check that update is necessary:
        if self.is_training:
            # basic gradient and regularization
            d_matrix = np.dot(sensitivity, x.T) / x.shape[1]
            d_matrix += (self.l1_param * np.sign(self.matrix) + self.l2_param * self.matrix)
            self.matrix -= lr * d_matrix
            
            ## bias gradient and regularization
            if self.use_bias:
                d_bias = np.sum(sensitivity, axis=1).reshape((-1, 1)) / x.shape[1]
                d_bias += (self.l1_param * np.sign(self.bias) + self.l2_param * self.bias)
                self.bias -= lr * d_bias


    @property
    def output_shape(self) -> Union[tuple, int, None]:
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
