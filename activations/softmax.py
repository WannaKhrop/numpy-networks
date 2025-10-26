"""
Module for the softmax activation function.

Author: Ivan Khrop
Date: 23.08.2025
"""

import numpy as np
from activations.activation import BaseActivation, ActivationType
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


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

    
    def __two_dimensional_forward(
        self, 
        x: np.ndarray, 
        *args, 
        **kwargs
    ) -> np.ndarray:
        """Compute the stable softmax activation function for 2-dimensional input."""
        # check that input is a 2-dimensional matrix
        assert len(x.shape) == 2, "Input value must be a column-vector or a matrix."

        # substract the max value for numerical stability
        result = (x - np.max(x, axis=0)) / self.temperature
        
        # calculate the softmax
        result = np.exp(result)

        # normalize the result remembering that first axis is batch size
        result = result / np.sum(result, axis=0)
        
        return result
    

    def __two_dimensional_backward(
        self, 
        sensitivity: np.ndarray, 
        x: np.ndarray, 
        *args, 
        **kwargs
    ) -> np.ndarray:
        """Compute the derivative of the softmax function for 2-dimensional input."""

        # check that input is a 2-dimensional matrix
        assert len(x.shape) == 2, "Input value must be a column-vector or a matrix."

        # calculate values of a function
        factor = self.forward(x) # (d, batch_size)

        # reshape to (batch_size, d, 1) and (batch_size, 1, d)
        X_batched = factor.T[:, :, None]        # (batch_size, d, 1)
        X_batched_T = factor.T[:, None, :]      # (batch_size, 1, d)

        # outer products (batch_size, d, d)
        matrix = -1.0 * np.matmul(X_batched, X_batched_T)
        
        # compute a new diagonal value
        idx = np.arange(x.shape[0])
        new_diagonal = factor.T * (1.0 - factor.T) # (batch_size, d)
        matrix[:, idx, idx] = new_diagonal
        matrix /= self.temperature

        # compute final derivative
        sensitivity_batched = sensitivity.T[:, :, None]

        # caclulate next sensetivity
        next_sensetivity: np.ndarray = np.matmul(matrix, sensitivity_batched) # (batch_size, d, 1)
        
        return next_sensetivity.squeeze(-1).T


    def __four_dimensional_forward(
        self,
        x: np.ndarray,
        *args,
        **kwargs
    ) -> np.ndarray:
        """
        Compute the stable softmax activation function for 4-dimensional input.  
        Usually used for attention data query/key matrices.

        Parameters
        ----------
        x : np.ndarray
            Input data of shape (batch_size, n_heads, seq_length, feature_dim)
        
        Returns
        -------
        np.ndarray
            Output data of the same shape as input
        """
        # check that input is a 4-dimensional tensor
        assert len(x.shape) == 4, "Input must be a 4-dimensional tensor."

        # substract the max value for numerical stability (axis=3 key dimension)
        result = (x - np.max(x, axis=3, keepdims=True)) / self.temperature
        
        # calculate the softmax
        result = np.exp(result)

        # normalize the result remembering that first axis is batch size
        result = result / np.sum(result, axis=3, keepdims=True)
        
        return result


    def __four_dimensional_backward(
        self,
        sensitivity: np.ndarray,
        x: np.ndarray,
        *args,
        **kwargs
    ) -> np.ndarray:
        return np.empty(0)


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Compute the stable softmax activation function."""
        # check that input is a 2-dimensional matrix
        if len(x.shape) == 2:
            return self.__two_dimensional_forward(x, *args, **kwargs)
        elif len(x.shape) == 4:
            return self.__four_dimensional_forward(x, *args, **kwargs)

        raise NotImplementedError(f"Softmax backward is not implemented for {len(x.shape)}-dimensional input yet.")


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

        # check that input is a 2-dimensional matrix
        if len(x.shape) == 2:
            return self.__two_dimensional_backward(sensitivity, x, *args, **kwargs)
        elif len(x.shape) == 4:
            return self.__four_dimensional_backward(sensitivity, x, *args, **kwargs)
        
        raise NotImplementedError(f"Softmax backward is not implemented for {len(x.shape)}-dimensional input yet.")


    def describe(self):
        """Describe the tanh activation function."""
        print("\n=============================================\n")
        print(f"Activation function = {self.name}")
        print(f"Temperature = {self.temperature}")
        print("\n=============================================\n")
