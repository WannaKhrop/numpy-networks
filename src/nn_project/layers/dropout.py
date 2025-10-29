"""
Module contains implementation of a dropout layer in a neural network.

Author: Ivan Khrop
Date: 19.08.2025
"""

# imports
from pydantic import Field
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from typing import Union, Any

class Dropout(BaseLayer):
    """Class representing a dropout layer in a neural network."""

    # basic parameters of the layer
    name: LayerType = Field(default="Dropout", frozen=True)

    # parameters of the layer
    p_value: float = Field(..., description="")
    rng: np.random.Generator = Field(default_factory=lambda: np.random.default_rng())
    seed: Union[int, None] = Field(default=None, description="Seed to initialize generator.")
    mask: np.ndarray = Field(default_factory=lambda: np.empty(0))

    class Config:
        arbitrary_types_allowed = True

    def model_post_init(self, __context: Any):
        # ensure parent hook is called
        super().model_post_init(__context)

        # validations
        if not (0.0 <= self.p_value < 1.0):
            raise ValueError("Dropout p_value must be in the range [0.0, 1.0).")

        # initialize random generator with seed
        self.rng = np.random.default_rng(self.seed)
    

    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Forward pass for the dropout layer."""
        if self.is_training:
            # create a mask with the same shape as input
            self.mask = np.array(self.rng.uniform(size=x.shape) >= self.p_value, dtype=x.dtype)
            return x * self.mask / (1.0 - self.p_value)
        else:
            # during inference, no dropout is applied
            return x
    

    def backward(self, sensitivity, *args, **kwargs):
        """Backward pass for the dropout layer."""
        # check if mask is created
        assert self.mask.size != 0, "Dropout mask is not created. Perform forward pass before backward."
        assert sensitivity.shape == self.mask.shape, "Sensitivity and mask shapes do not match."

        # return the sensitivity masked by the dropout mask
        if self.is_training:
            return sensitivity * self.mask / (1.0 - self.p_value)
        else:
            return sensitivity
