"""
Module contains implementation of a input layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
import numpy as np
from base.layer import BaseLayer, LayerType
from pydantic import Field
from typing import Union, Any

class InputLayer(BaseLayer):
    """Class representing an input layer in a neural network."""

    # layer specific fields
    name: LayerType = Field(default="Input", frozen=True)


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Forward pass for the input layer.""" 
        # check input shape
        if type(self.input_shape) is tuple:
            assert x.shape[1:] == self.input_shape, "Input shape does not match the layer's input shape."
        elif type(self.input_shape) is int:
            assert x.shape[0] == self.input_shape, "Input shape does not match the layer's input shape."

        # return the answer
        return x
    

    def __call__(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Call method for the input layer."""
        return self.forward(x, *args, **kwargs)


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Backward pass for the input layer."""
        return sensitivity
    

    def update(self, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # Input layer does not have parameters to update
        pass  


    @property
    def output_shape(self) -> Union[tuple, int, None]:
        """Get the output shape of the input layer."""
        # same as input shape
        return self.input_shape

    
    def to_json(self) -> dict[str, Any]:
        """Convert the input layer to a JSON serializable format."""
        return self.model_dump()
    

    def describe(self):
        """Describe the input layer with important parameters."""
        # print the layer type and input shape
        print('\n=============================================\n')
        print('Layer = {}'.format(self.name))
        print('Input shape = {}'.format(self.input_shape))
        print('\n=============================================\n')


    def clip(self):
        """
        Clip the parameters of the layer to the specified range.
        
        Input layer does not have parameters to clip.
        """
        pass
    

    def forget(self):
        """
        Apply forgetting mechanism to the layer.
        
        Input layer does not have parameters to forget.
        """
        pass
