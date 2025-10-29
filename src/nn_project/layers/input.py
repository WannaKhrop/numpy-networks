"""
Module contains implementation of a input layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from pydantic import Field
from typing import Union, Any

class InputLayer(BaseLayer):
    """Class representing an input layer in a neural network."""

    # layer specific fields
    input_shape: int | tuple = Field(description="Shape of the input data")
    name: LayerType = Field(default="Input", frozen=True)


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

        # check the input shape
        if type(self.input_shape) not in [int, tuple]:
            raise ValueError("Input shape must be either an integer or a tuple for Input layer.")
        
        # if input shape is a tuple, then only 3D data is allowed
        # namely (width, height, channels)
        if type(self.input_shape) is tuple and len(self.input_shape) != 3:
            raise ValueError(
                "Input shape tuple must have length 3 for Input layer."
                "Follow (width, height, channels) format."
            )
    
        # if input shape is an integer, then it must be greater than 0
        if type(self.input_shape) is int and self.input_shape <= 0:
            raise ValueError("Input shape must be greater than 0 for Input layer.")


    def forward_check(self, x: np.ndarray, *args, **kwargs):
        if type(self.input_shape) is tuple:
            # check that input shape matches
            if len(x.shape) != 4:
                raise ValueError(
                    "Input data must be 4D tensor for Input layer with tuple input shape."
                    " Follow (batch_size, width, height, channels) format."
                )
            
            # check diimensions of the input
            if x.shape[1:] != self.input_shape:
                raise ValueError(
                    "Input shape does not match the layer's input shape."
                    f" Expected {self.input_shape}, got {x.shape[1:]}."
                )
        
        elif type(self.input_shape) is int:
            
            # check that input shape matches
            if len(x.shape) != 2:
                raise ValueError(
                    "Input data must be 2D tensor for Input layer with integer input shape."
                    " Follow (batch_size, features) format."
                )
            
            # check diimensions of the input
            if x.shape[1] != self.input_shape:
                raise ValueError(
                    "Input shape does not match the layer's input shape."
                    f" Expected {self.input_shape}, got {x.shape[1]}."
                )

        else:
            raise ValueError("Input shape must be either an integer or a tuple for Input layer.")


    def backward_check(self, sensitivity: np.ndarray, *args, **kwargs):
        if type(self.input_shape) is tuple:
            # check that sensitivity shape matches
            if len(sensitivity.shape) != 4:
                raise ValueError(
                    "Sensitivity data must be 4D tensor for Input layer with tuple input shape."
                    " Follow (batch_size, width, height, channels) format."
                )
            
            # check diimensions of the sensitivity
            if sensitivity.shape[1:] != self.input_shape:
                raise ValueError(
                    "Sensitivity shape does not match the layer's input shape."
                    f" Expected {self.input_shape}, got {sensitivity.shape[1:]}."
                )
            
        elif type(self.input_shape) is int:
            
            # check that sensitivity shape matches
            if len(sensitivity.shape) != 3:
                raise ValueError(
                    "Sensitivity data must be 3D tensor for Input layer with integer input shape."
                    " Follow (batch_size, features, 1) format."
                )
            
            # check diimensions of the sensitivity
            if sensitivity.shape[1] != self.input_shape:
                raise ValueError(
                    "Sensitivity shape does not match the layer's input shape."
                    f" Expected {self.input_shape}, got {sensitivity.shape[1]}."
                )
            
            # check that last dimension is 1
            if sensitivity.shape[2] != 1:
                raise ValueError(
                    "The last dimension of sensitivity must be 1 for Input layer with integer input shape."
                    f" Got {sensitivity.shape[2]}."
                )
            
        else:
            raise ValueError("Input shape must be either an integer or a tuple for Input layer.")


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Forward pass for the input layer.""" 
        # check the input
        self.forward_check(x, *args, **kwargs)

        # the result fully depends on the input data
        if type(self.input_shape) is tuple:
            return x
        elif type(self.input_shape) is int:
            return x.reshape((x.shape[0], self.input_shape, 1))
        else:
            raise ValueError("Input shape must be either an integer or a tuple for Input layer.")
    

    def __call__(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Call method for the input layer."""
        return self.forward(x, *args, **kwargs)


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Backward pass for the input layer."""
        # check the sensitivity
        self.backward_check(sensitivity, *args, **kwargs)

        # the result fully depends on the sensitivity
        if type(self.input_shape) is tuple:
            return sensitivity
        elif type(self.input_shape) is int:
            batch_size = sensitivity.shape[0]
            return sensitivity.reshape((batch_size, self.input_shape))
        else:
            raise ValueError("Input shape must be either an integer or a tuple for Input layer.")
    

    def update(self, *args, **kwargs):
        """Update the layer's parameters based on the sensitivity and learning rate."""
        # Input layer does not have parameters to update
        self.update_check(*args, **kwargs)


    @property
    def output_shape(self) -> Union[tuple, int, None]:
        """Get the output shape of the input layer."""
        # same as input shape
        if type(self.input_shape) is tuple:
            return self.input_shape
        elif type(self.input_shape) is int:
            return self.input_shape
        else:
            return None

    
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
