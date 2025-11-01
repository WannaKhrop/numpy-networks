"""
Module contains basic interface for all loss functions.

Author: Ivan Khrop
Date: 24.08.2025
"""

from nn_project.base.differentiate import Differentiable
import numpy as np
from pydantic import Field

class BaseLoss(Differentiable):
    """General interface for loss functions."""

    is_differentiable: bool = Field(
        default=False, 
        description="Flag indicating whether the object is differentiable.",
        frozen=True,
    )

    def forward(
            self, 
            predict: np.ndarray, 
            target: np.ndarray, 
            *args, 
            **kwargs
        ) -> np.float64:
        # check if predict and target have the same shape
        raise NotImplementedError


    def backward(
            self, 
            predict: np.ndarray, 
            target: np.ndarray,
            *args,
            **kwargs,
        ) -> np.ndarray:
        raise NotImplementedError


    def __call__(
            self,
            *args, 
            **kwargs
        ) -> np.float64:
        # Forward pass to calculate the loss.
        return self.forward(*args, **kwargs)


    def describe(self):
        raise NotImplementedError