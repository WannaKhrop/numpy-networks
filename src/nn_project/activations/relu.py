"""
Module for the relu activation function and its derivatives.

Author: Ivan Khrop
Date: 23.08.2025
"""

import numpy as np
from nn_project.activations.activation import BaseActivation, ActivationType
from pydantic import Field

class ReLU(BaseActivation):
    """Class representing the ReLU activation function."""

    name: ActivationType = Field(
        default="relu", 
        description="Name of the activation function",
        frozen=True,
    )


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the ReLU activation function."""
        # identify negative values and put 0.0 on them
        result = np.copy(x)
        result[result < 0.0] = 0.0
        
        # return the value
        return result


    def backward(self, sensitivity: np.ndarray, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the derivative of the ReLU function."""
        factor = np.array(x > 0.0, dtype=float)
        return sensitivity * factor


class LeakyReLU(BaseActivation):
    """Class representing the leaky ReLU activation function."""

    gamma: float = Field(default=0.0, description="Multiplicator for leaky ReLU function.", lt=0.5)

    name: ActivationType = Field(
        default="leaky_relu", 
        description="Name of the activation function",
        frozen=True,
    )


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the Leaky ReLU activation function."""
        # identify negative values and put 0.0 on them
        result = np.copy(x)
        result[result < 0.0] *= self.gamma
        
        # return the value
        return result


    def backward(self, sensitivity: np.ndarray, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the derivative of the Leaky ReLU function."""
        # calculate factor
        factor = np.where(x > 0.0, 1.0, self.gamma)

        # update sensitivity
        return sensitivity * factor

# !!! TODO !!!
# Add GeLU and Mish and Swish