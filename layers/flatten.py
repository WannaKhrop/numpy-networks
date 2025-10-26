"""
Module contains implementation of a flatten layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
import numpy as np
from base.layer import BaseLayer, LayerType
from typing import Union, Any
from pydantic import Field, model_validator

class Flatten(BaseLayer):
    """
    Class representing a flatten layer in a neural network.
    
    In this case the input is a 3-dimensional tensor.  
    The output is a 2-dimensional tensor where the first dimension is the flattened input and the second dimension is the batch size.
    """

    # layer specific fields
    name: LayerType = Field(default="Flatten", frozen=True)

    @model_validator(mode="before")
    def validate_input_shape(cls, values):
        # ensure input_shape is provided and is a tuple
        if 'input_shape' not in values or not isinstance(values['input_shape'], tuple):
            raise ValueError("Input shape must be provided as a tuple for Flatten layer.")
        
        if len(values['input_shape']) != 3:
            raise ValueError("Input shape must be 3-dimensional for Flatten layer.") 

        return values


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Forward pass for the input layer.
        
        In this case the input is a 4-dimensional tensor where the first dimension is the batch size.
        """ 
        # check that input is a 4-dimensional tensor
        assert len(x.shape) == 4, "Input must be a 4-dimensional tensor for Flatten layer."

        # check that input shape matches the layer's input shape
        assert x.shape[1:] == self.input_shape, "Input shape does not match the layer's input shape."

        # flatten the input tensor to a 2-dimensional tensor
        return np.copy(x).reshape((x.shape[0], -1)).T


    def __call__(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Call method for the flatten layer."""
        return self.forward(x, *args, **kwargs)


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Backward pass for the input layer.
        
        In this case the sensitivity is a 2-dimensional tensor where the second dimension is the batch size.
        """
        # check that sensitivity is a 2-dimensional tensor
        assert len(sensitivity.shape) == 2, "Sensitivity must be a 2-dimensional tensor for Flatten layer."

        # check that sensitivity shape matches the layer's output shape
        assert sensitivity.shape[0] == self.output_shape, "Sensitivity shape does not match the layer's output shape."

        # check that input shape is a tuple (dummy check, as it was tested in __init__)
        assert type(self.input_shape) is tuple, "Input shape must be a tuple for Flatten layer."

        # restore the original shape of the input tensor
        new_shape = (sensitivity.T.shape[0], *self.input_shape)
        
        # reshape the sensitivity to the original input shape
        return sensitivity.T.reshape(new_shape)

    
    def update(self, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # Flatten layer does not have parameters to update
        pass  


    @property
    def output_shape(self) -> Union[tuple, int, None]:
        """Get the output shape of the input layer."""
        # multidimensional input is flattened to a single dimension
        return np.prod(self.input_shape) if type(self.input_shape) is tuple else self.input_shape

    
    def to_json(self) -> dict[str, Any]:
        """Convert the input layer to a JSON serializable format."""
        return self.model_dump()
    

    def describe(self):
        """Describe the input layer with important parameters."""
        # print the layer type and input shape
        print('\n=============================================\n')
        print('Layer = {}'.format(self.name))
        print('Input shape = {}'.format(self.input_shape))
        print('Resulting shape = {}'.format(self.output_shape))
        print('\n=============================================\n')


    def clip(self):
        """
        Clip the parameters of the layer to the specified range.
        
        Flatten layer does not have parameters to clip.
        """
        pass
    

    def forget(self):
        """
        Apply forgetting mechanism to the layer.
        
        Input layer does not have parameters to forget.
        """
        pass
