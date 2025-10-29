"""
Module condains the base layer interface for all layers in a neural network.

Author: Ivan Khrop
Date: 11.08.2025
"""

from pydantic import BaseModel, Field
import numpy as np
from nn_project.base.differentiate import Differentiable
from typing import Literal, Union, Any

# define all available layer types
LayerType = Literal[
    "Dense", 
    "Conv2D", 
    "Flatten", 
    "DenseRNN", 
    "Dropout", 
    "AttentionBlock",
    "Input",
    "KeyQueryValueBlock",
    "ReshaperLayer",
]

class BaseLayer(Differentiable, BaseModel):
    """
    Base class for all layers in the project.
    
    Attributes
    ----------
    layer_type : LayerType
        Type of the layer, defined by LayerType.
    input_shape : Union[tuple, int, None]
        Shape of the input to the layer, can be a tuple or an integer.
    output_shape : Union[tuple, int, None]
        Shape of the output from the layer, can be a tuple or an integer.
    apply_clipping : bool
        Flag to apply clipping to the layer's parameters.
    clip_low : float
        Lower bound for clipping.
    clip_high : float
        Upper bound for clipping.
    apply_forgetting : bool
        Flag to apply forgetting mechanism.
    forget_prob : float
        Probability of forgetting in the layer.
    is_reccurent: bool
        Flag that layer is reccurent and requires sequences as input.
    """

    # layer specific fields
    name: LayerType = Field(..., description="Type of the layer")
    input_shape: Union[tuple, int, None] = Field(None, description="Shape of the input to the layer")

    # flags for layer behavior
    apply_clipping: bool = Field(default=False, description="Flag to apply clipping to the layer's parameters")
    clip_low: float = Field(default=-1.0, description="Lower bound for clipping")
    clip_high: float = Field(default=1.0, description="Upper bound for clipping")

    apply_forgetting: bool = Field(default=False, description="Flag to apply forgetting mechanism")
    forget_prob: float = Field(default=0.0, description="Probability of forgetting in the layer")

    # reccurent flag
    is_reccurent: bool = Field(default=False, description="Flag that layer is reccurent.")

    class Config:
        arbitrary_types_allowed = True,
        json_encoders = {
            np.ndarray: lambda v: v.tolist()
        }

    
    @property
    def output_shape(self) -> Union[tuple, int, None]:
        """
        Returns the output shape of the layer.
        
        This method should be implemented in subclasses to return the actual output shape.
        """
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    @property
    def amount_of_parameters(self) -> int:
        """
        Returns the output shape of the layer.
        
        This method should be implemented in subclasses to return the actual output shape.
        """
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def __call__(self, *args, **kwargs) -> np.ndarray:
        """Run the layer."""
        return self.forward(*args, **kwargs)
    

    def forward_check(self, x: np.ndarray, *args, **kwargs):
        """Check if the input is valid for the forward pass."""
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def backward_check(self, sensitivity: np.ndarray, *args, **kwargs):
        """Check if the sensitivity is valid for the backward pass."""
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def update_check(self, sensitivity: np.ndarray, x: np.ndarray, lr: float, *args, **kwargs):
        """Check if the parameters are valid for the update pass."""
        # check that learning rate is positive
        if lr <= 0:
            raise ValueError("Learning rate must be positive.")
        
        # perform forward and backward checks
        self.backward_check(sensitivity, *args, **kwargs)
        self.forward_check(x, *args, **kwargs)

        # check that sensitivity and input have matching batch sizes
        if sensitivity.shape[0] != x.shape[0]:
            raise ValueError(
                "Batch size of sensitivity and input must match."
                f" Got {sensitivity.shape[0]} and {x.shape[0]}."
            )
    

    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Pass input data through the layer and return the result."""
        raise NotImplementedError("Method is not implemented in the base layer class.")


    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Backward pass through the layer, calculating gradients and updating parameters."""
        raise NotImplementedError("Method is not implemented in the base layer class.")


    def update(self, sensitivity: np.ndarray, x: np.ndarray, lr: float, *args, **kwargs):
        raise NotImplementedError("Method is not implemented in the base layer class.")


    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def clip(self):
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def forget(self):
        raise NotImplementedError("Method is not implemented in the base layer class.")
    

    def describe(self):
        raise NotImplementedError("Method is not implemented in the base layer class.")
