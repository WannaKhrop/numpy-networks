"""
Module for the hyperbolic tangent (tanh) activation function.

Author: Ivan Khrop
Date: 23.08.2025
"""

import numpy as np
from nn_project.activations.activation import BaseActivation, ActivationType
from pydantic import Field

class Tanh(BaseActivation):
    """Class representing the hyperbolic tangent (tanh) activation function."""

    name: ActivationType = Field(
        default="tanh", 
        description="Name of the activation function",
        frozen=True,
    )


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the tanh activation function."""
        return np.tanh(x)


    def backward(self, sensitivity: np.ndarray, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the derivative of the tanh function."""
        return sensitivity * (1 - np.tanh(x) ** 2)
