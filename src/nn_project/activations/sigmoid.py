"""
Module for the sigmoid activation function.

Author: Ivan Khrop
Date: 23.08.2025
"""

import numpy as np
from nn_project.activations.activation import BaseActivation, ActivationType
from pydantic import Field

class Sigmoid(BaseActivation):
    """Class representing the sigmoid activation function."""

    name: ActivationType = Field(
        default="sigmoid", 
        description="Name of the activation function",
        frozen=True,
    )


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the stable sigmoid activation function."""
        # substract the max value for numerical stability
        # positive values and zeros
        pos_values = np.where(x > 0.0, x, 0.0)
        pos_values = 1.0 / (1.0 + np.exp(-pos_values))
        pos_values = np.where(x > 0.0, pos_values, 0.0)
        
        # negative values
        neg_values = np.where(x <= 0.0, x, 0.0)
        neg_values = np.exp(neg_values) / (1.0 + np.exp(neg_values))
        neg_values = np.where(x <= 0.0, neg_values, 0.0)
        
        # return the sum !!!
        return pos_values + neg_values


    def backward(
            self, 
            sensitivity: np.ndarray,
            x: np.ndarray, 
            *args, 
            **kwargs
        ) -> np.ndarray:
        """Compute the derivative of the sigmoid function."""
        super().backward(sensitivity, *args, **kwargs)

        # calculate derivatives
        factor = self.forward(x)
        return sensitivity * factor * (1 - factor)
