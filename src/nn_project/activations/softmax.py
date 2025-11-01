"""
Module for the softmax activation function.

Author: Ivan Khrop
Date: 23.08.2025
"""

import numpy as np
from nn_project.activations.activation import BaseActivation, ActivationType
from pydantic import Field

class Softmax(BaseActivation):
    """Class representing the softmax activation function."""

    temperature: float = Field(
        default=1.0, 
        description="Temperature parameter for softmax function",
        gt=1e-3,
    )

    name: ActivationType = Field(
        default="softmax", 
        description="Name of the activation function",
        frozen=True,
    )

    axis_to_apply: int = Field(
        default=0,
        description="Axis to apply the softmax function on",
    )


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

        # validate axis to apply
        if self.axis_to_apply < 0:
            raise ValueError("Axis to apply must be non-negative for Softmax activation.")


    def __two_dimensional_backward(
        self, 
        sensitivity: np.ndarray, 
        factor: np.ndarray,
        d_size: int,
        *args, 
        **kwargs
    ) -> np.ndarray:
        """Compute the derivative of the softmax function for 2-dimensional input."""

        # check that the provided inputs are valid
        assert len(factor.shape) == 2, "Input value must be a column-vector or a matrix."
        assert sensitivity.shape == factor.shape, "Sensitivity and input must have the same shape."
        assert d_size > 0, "Dimension size must be positive."
        assert factor.shape[1] == d_size, "Dimension size does not match input shape."

        # reshape to (batch_size, d, 1) and (batch_size, 1, d)
        X_batched = factor[:, :, None]     # (batch_size, d, 1)
        X_batched_T = factor[:, None, :]   # (batch_size, 1, d)
        sensitivity_batched = sensitivity[:, :, None] # (batch_size, d, 1)

        # outer products (batch_size, d, d)
        matrix = -1.0 * np.matmul(X_batched, X_batched_T)
        
        # compute a new diagonal values
        idx = np.arange(d_size)
        new_diagonal = factor * (1.0 - factor) # (batch_size, d)
        matrix[:, idx, idx] = new_diagonal
        matrix /= self.temperature

        # compute final derivative to get next sensetivity
        next_sensetivity: np.ndarray = np.matmul(matrix, sensitivity_batched) # (batch_size, d, 1)

        # remove the last axis to get the original shape
        next_sensetivity = next_sensetivity.squeeze(axis=2)
        return next_sensetivity


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the stable softmax activation function."""
        # check that input is a 2-dimensional matrix
        if len(x.shape) < self.axis_to_apply + 1:
            raise ValueError(
                f"Input data must have at least {self.axis_to_apply + 1} dimensions "
                f"to apply softmax on axis {self.axis_to_apply}. Got {len(x.shape)} dimensions."
            )

        # get the maximal values along the axes where softmax is applied
        max_values: np.ndarray = x.max(axis=self.axis_to_apply, keepdims=True)

        # substract the max value for numerical stability
        result = (x - max_values) / self.temperature
        result = np.exp(result)

        # normalize the result along the specified axis
        sum_values: np.ndarray = result.sum(axis=self.axis_to_apply, keepdims=True)
        result = result / sum_values

        return result


    def backward(
        self, 
        sensitivity: np.ndarray, 
        x: np.ndarray, 
        *args, 
        **kwargs
    ) -> np.ndarray:
        """Compute the derivative of the softmax function."""
        # dimensionality check
        assert sensitivity.shape == x.shape, "Sensitivity and input must have the same shape."

        # ========================================
        # Intialize the basic variables
        # ========================================
        # memorize the original shape of the input
        original_shape = x.shape

        # calculate the values of the function
        factor = self.forward(x)

        # create views for the following computations
        sensitivity_view = sensitivity.view()
        factor_view = factor.view()

        # ========================================
        # Create mapping for axes reshaping
        # ========================================
        # Forward mapping moves the axis to apply to the last position
        axes_mapping = {
            i: i for i in range(len(original_shape))
        }
        axes_mapping[len(original_shape) - 1] = self.axis_to_apply
        axes_mapping[self.axis_to_apply] = len(original_shape) - 1

        axes_positions = [
            axes_mapping[i] for i in range(len(original_shape))
        ]

        # apply transpose to move the axis to apply to the last position
        sensitivity_view = sensitivity_view.transpose(axes_positions)
        factor_view = factor_view.transpose(axes_positions)
        updated_shape: tuple[int, ...] = sensitivity_view.shape
        d_size = updated_shape[-1]

        # reshape the views to 2-dimensional matrices
        # new shape will be (N, d) where d is the size along the axis to apply
        # and N is the product of all other dimensions
        # this allows us to compute the derivative in a batch mode
        # by treating each slice along the axis as a separate instance
        sensitivity_view_2d = sensitivity_view.reshape(-1, d_size)
        factor_view_2d = factor_view.reshape(-1, d_size)

        next_sensitivity: np.ndarray = self.__two_dimensional_backward(
            sensitivity=sensitivity_view_2d,
            factor=factor_view_2d,
            d_size=d_size,
        )

        # reshape back
        next_sensitivity = next_sensitivity.reshape(updated_shape)

        # transpose back
        next_sensitivity = next_sensitivity.transpose(axes_positions)

        return next_sensitivity


    def describe(self):
        """Describe the tanh activation function."""
        print("\n=============================================\n")
        print(f"Activation function = {self.name}")
        print(f"Temperature = {self.temperature}")
        print("\n=============================================\n")
