"""
Module contains the base differentiation interface for all the differentiable objects.

Author: Ivan Khrop
Date: 11.08.2025
"""

from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import Union
import numpy as np

class Differentiable(ABC, BaseModel):
    """
    Base class for differentiable objects.

    Attributes
    ----------
    is_training : bool
        Flag indicating whether the object is in training mode.
    """

    __is_training: bool = True

    @property
    def is_training(self) -> bool:
        """Flag indicating whether the object is in training mode."""
        return self.__is_training

    @is_training.setter
    def is_training(self, value: bool):
        self.__is_training = value


    @abstractmethod
    def forward(self, *args, **kwargs) -> Union[np.ndarray, np.float64]:
        """
        Abstract method to differentiate the object.
        Should be implemented by subclasses.
        """
        pass


    @abstractmethod
    def backward(self, *args, **kwargs) -> Union[np.ndarray, np.float64]:
        """
        Abstract method to compute the gradient of the object.
        Should be implemented by subclasses.
        """
        pass


    @abstractmethod
    def describe(self):
        """Describe the functional object with important parameters."""
        pass


    class Config:
        arbitrary_types_allowed = True