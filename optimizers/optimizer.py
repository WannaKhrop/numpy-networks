"""
Module contains basic optimizer interface.

Author: Ivan Khrop
Date: 24.08.2025
"""

from pydantic import BaseModel, Field
from abc import ABC

class BaseOptimizer(ABC, BaseModel):
    """Base optimizer interface."""

    lr: float = Field(default=1e-3, description="Learning rate of the optimizer.", gt=0.0)


    class Config:
        arbitrary_types_allowed = True


