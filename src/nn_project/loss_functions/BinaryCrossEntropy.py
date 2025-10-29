"""
Module for Binary Cross Entropy Loss Function.

Author: Ivan Khrop
Date: 13.08.2025
"""

from nn_project.loss_functions.loss import BaseLoss
import numpy as np

class BinaryCrossEntropy(BaseLoss):
    """
    Binary Cross Entropy Loss Function.
    
    This class implements the binary cross entropy loss function, which is commonly used in binary classification tasks.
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
    
        # check if both predict and target contain values in the range (0, 1)
        if not np.all((predict > 0) & (predict < 1)) or not np.all((target >= 0) & (target <= 1)):
            raise ValueError("Predict values must be in the range (0, 1) and target values must be in the range [0, 1].")

        # calculate binary cross entropy
        error = -1.0 * (target * np.log(predict) + (1.0 - target) * np.log(1.0 - predict))
        
        return np.sum(error)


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
    
        # check if both predict and target contain values in the range (0, 1)
        if not np.all((predict > 0) & (predict < 1)) or not np.all((target >= 0) & (target <= 1)):
            raise ValueError("Predict values must be in the range (0, 1) and target values must be in the range [0, 1].")
        
        #size = predict.shape[0] * predict.shape[1]
        grad = -1.0 * (target / predict) + (1.0 - target) / (1.0 - predict)
        return grad


    def describe(self):
        raise NotImplementedError
