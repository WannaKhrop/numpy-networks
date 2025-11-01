"""
Module for Mean Squared Error Loss Function.

Author: Ivan Khrop
Date: 13.08.2025
"""

from nn_project.loss_functions.loss import BaseLoss
import numpy as np

class MSELoss(BaseLoss):
    """
    Mean Squared Error Loss Function.

    This class implements the mean squared error loss function, which is commonly used in regression tasks.
    """
    
    def forward(
            self, 
            predict: np.ndarray, 
            target: np.ndarray, 
            *args, 
            **kwargs
        ) -> np.float64:
        # check if predict and target have the same shape
        if predict.shape != target.shape:
            raise ValueError("Predict and target must have the same shape.")

        # calculate binary cross entropy
        error = (predict - target) ** 2
        
        return np.mean(np.sum(error, axis=1))


    def backward(
            self, 
            predict: np.ndarray, 
            target: np.ndarray,
            *args,
            **kwargs,
        ) -> np.ndarray:

        # check if predict and target have the same shape
        if predict.shape != target.shape:
            raise ValueError("Predict and target must have the same shape.")
        
        grad: np.ndarray = 2.0 * (predict - target) / predict.shape[0]
        return grad


    def describe(self):
        raise NotImplementedError
