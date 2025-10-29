"""
Module contains implementation of reshape layer in a neural network.

Author: Ivan Khrop
Date: 29.10.2025
"""

# imports
import numpy as np
from nn_project.base.layer import BaseLayer, LayerType
from pydantic import Field
from typing import Iterable

class ReshaperLayer(BaseLayer):
    """Class representing a reshaper layer in a neural network."""

    name: LayerType = Field(default="ReshaperLayer", frozen=True)
    target_shape: tuple[int, ...] | int = Field(
        ...,
        description="Shape of the output of this layer."
    )

    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)
        
        # if input shape is a tuple, then only 3D data is allowed
        # namely (width, height, channels)
        if type(self.target_shape) is tuple and len(self.target_shape) < 3:
            raise ValueError(
                "Target shape tuple must have length at least 3."
                "Follow (width, height, channels) format."
            )
    
        # if input shape is an integer, then it must be greater than 0
        if type(self.target_shape) is int and self.target_shape <= 0:
            raise ValueError("Target shape must be greater than 0.")

    @property
    def output_shape(self) -> tuple[int, ...] | int:
        """Get the output shape of the input layer."""
        # same as target shape
        return self.target_shape


    def __get_total_elements(self, dims: Iterable[int]) -> int:
        """
        Get the total amount of elements in matrix with the provided dimensions.
        
        Parameters
        ----------
        dims: Iterable[int]
            Dimensions of the matrix to estimate.
        
        Returns
        -------
        int
            Total amount of elements.
        """
        total = 1
        for d_size in dims:
            total *= d_size

        return total


    def forward_check(self, x: np.ndarray, *args, **kwargs):
        # each input must be at least 3-dimensional
        if len(x.shape) < 3:
            raise ValueError(
                "The provided input must have at least 3 dimensions."
                "Follow the convention: (batch_size, d_size, 1) or (batch_size, d1, d2, ...)"
            )
        
        # get the batch size and other dimensions
        dims = [int(elem) for elem in x.shape[1:]]
        total_input = self.__get_total_elements(dims)

        # check that target shape is reachable from the current shape
        if type(self.target_shape) is int:
            total_target = self.target_shape
        elif type(self.target_shape) is tuple:
            total_target = self.__get_total_elements(self.target_shape)

        if total_input != total_target:
            raise ValueError(
                f"The input of shape {x.shape[1:]} can not be reshaped to {self.output_shape}"
            )


    def backward_check(self, sensitivity: np.ndarray, *args, **kwargs):
        # check that input shape is not None
        if self.input_shape is None:
            raise ValueError(
                "Call forward() method before calling backward()"
            )

        # check that the provided sensitivity is of same batch size
        if sensitivity.shape[0] != self.input_shape[0]:
            raise ValueError(
                "The provided sensitivity and used input have different batches."
                f"Sensitivity: {sensitivity.shape[0]}, Input: {self.input_shape[0]}"
            )
        
        input_total = self.__get_total_elements(self.input_shape[1:])
        sensitivity_total = self.__get_total_elements(sensitivity.shape[1:])

        # check that totals are identical and backward convetsion possbile
        if input_total != sensitivity_total:
            raise ValueError(
                "Convertion is not possible."
                f"Input: {self.input_shape}, Sensitivity: {sensitivity.shape}"
            )
        
        # check that sensitivity matches the output shape
        if type(self.target_shape) is int:
            if len(sensitivity.shape) != 2:
                raise ValueError(
                    "The provided sensitivities must be 2-dimensional"
                    "Follow the notation: (batch_size, d_size)"
                )

            if sensitivity.shape[1] != self.target_shape:
                raise ValueError(
                    "The provided sensitivity does not match the dimension of the layer"
                    f"Sensitivity shape: {sensitivity.shape}, Required d_size:{self.target_shape}"
                )
        
        # in case of tuple
        if type(self.target_shape) is tuple:
            if len(sensitivity.shape[1:]) != self.target_shape:
                raise ValueError(
                    "The provided sensitivity does match the target shape"
                    f"Sensitivity: {sensitivity.shape}, Target: {self.target_shape}"
                )


    def forward(self, x: np.ndarray, *args, **kwargs):
        # check the correctness of the input
        self.forward_check(x)

        # store the input shape
        self.input_shape = tuple(x.shape)

        # convert to the target shape
        b_size: int = int(x.shape[0])

        if type(self.target_shape) is int:
            return x.reshape(
                (b_size, self.target_shape)
            )

        elif type(self.target_shape) is tuple:
            return x.reshape(
                (b_size, *self.target_shape)
            )
        
        raise ValueError(f"Unknown type for reshape {type(self.target_shape)}")


    def backward(self, sensitivity: np.ndarray, *args, **kwargs):
        # check the correctness
        self.backward_check(sensitivity)

        return sensitivity.reshape(self.input_shape)
    
    
    def update(self, *args, **kwargs):
        # move input shape back to None
        self.input_shape = None
