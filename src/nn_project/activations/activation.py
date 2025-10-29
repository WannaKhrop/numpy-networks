"""
Module contains general factory for activation functions.

Author: Ivan Khrop
Date: 23.08.2025
"""

from typing import Literal
import numpy as np
from nn_project.base.differentiate import Differentiable
from pydantic import Field


ActivationType = Literal[
    "relu", 
    "sigmoid", 
    "tanh", 
    "softmax", 
    "leaky_relu", 
    "swish", 
    "mish",
    "gelu",
]


class BaseActivation(Differentiable):
    """Base class for activation functions."""

    name: ActivationType = Field(..., description="Name of the activation function")


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the activation function."""
        # store the result if necessary
        raise NotImplementedError


    def backward(self, sensitivity: np.ndarray, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the derivative of the function."""
        raise NotImplementedError


    def __call__(self, *args, **kwargs) -> np.ndarray:
        """Make the class instance callable."""
        return self.forward(*args, **kwargs)


    def update(self, *args, **kwargs):
        """Update parameters of a layer."""
        # no need since it's an activation function
        pass


    def to_json(self) -> dict:
        """Convert the tanh activation function to a JSON serializable format."""
        return self.model_dump()


    def describe(self):
        """Describe the tanh activation function."""
        print("\n=============================================\n")
        print(f"Activation function = {self.name.capitalize()}")
        print("\n=============================================\n")
