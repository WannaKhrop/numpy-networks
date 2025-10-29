"""
Module contains implementation of a flatten layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from typing import Union, Any
from pydantic import Field

class Flatten(BaseLayer):
    """
    Class representing a flatten layer in a neural network.
    
    In this case the input is a 3-dimensional tensor of shape (width, height, channels).  
    The output is a 3-dimensional tensor of shape (batch_size, input_shape[0] * input_shape[1] * input_shape[2], 1).
    """

    # layer specific fields
    input_shape: tuple = Field(description="Shape of the input data")
    name: LayerType = Field(default="Flatten", frozen=True)

    def model_post_init(self, __context):
        # check that input shape is a tuple
        if type(self.input_shape) is not tuple:
            raise ValueError("Input shape must be a tuple for Flatten layer.")
        
        # check that input shape has length 3
        if len(self.input_shape) != 3:
            raise ValueError(
                "Input shape tuple must have length 3 for Flatten layer."
                " Follow (width, height, channels) format."
            )


    def forward_check(self, x: np.ndarray, *args, **kwargs):
        # check that input is a 4-dimensional tensor
        if len(x.shape) != 4:
            raise ValueError(
                "Input data must be 4D tensor for Flatten layer."
                " Follow (batch_size, width, height, channels) format."
            )
        
        # check that input shape matches the layer's input shape
        if x.shape[1:] != self.input_shape:
            raise ValueError(
                "Input shape does not match the layer's input shape."
                f" Expected {self.input_shape}, got {x.shape[1:]}."
            )


    def backward_check(self, sensitivity: np.ndarray, *args, **kwargs):
        # check that sensitivity is a 3-dimensional tensor
        if len(sensitivity.shape) != 3:
            raise ValueError(
                "Sensitivity must be 3-dimensional tensor for Flatten layer."
                " Follow (batch_size, flattened_size, 1) format."
            )
        
        # check that sensitivity shape matches the layer's output shape
        if sensitivity.shape[1] != self.output_shape:
            raise ValueError(
                "Sensitivity shape does not match the layer's output shape."
                f" Expected {self.output_shape}, got {sensitivity.shape[1]}."
            )
        
        # check that last dimension is 1
        if sensitivity.shape[2] != 1:
            raise ValueError(
                "The last dimension of sensitivity must be 1 for Flatten layer."
                f" Got {sensitivity.shape[2]}."
            )


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Forward pass for the input layer.
        
        In this case the input is a 4-dimensional tensor where the first dimension is the batch size.
        """
        # check that input data shape matches the layer
        self.forward_check(x, *args, **kwargs)

        # flatten the input tensor except for the batch size
        batch_size = x.shape[0]
        flattened_size = np.prod(self.input_shape)
        return x.reshape((batch_size, flattened_size, 1))


    def __call__(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Call method for the flatten layer."""
        return self.forward(x, *args, **kwargs)


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Backward pass for the input layer.
        
        In this case the sensitivity is a 2-dimensional tensor where the second dimension is the batch size.
        """
        # check the sensitivity
        self.backward_check(sensitivity, *args, **kwargs)
        
        # reshape the sensitivity to the original input shape
        batch_size = sensitivity.shape[0]
        return sensitivity.reshape(batch_size, *self.input_shape)

    
    def update(self, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # Flatten layer does not have parameters to update
        self.update_check(*args, **kwargs)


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
