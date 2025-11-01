"""
Module represents the base network inteface for all networks in this project.

Author: Ivan Khrop
Date: 13.08.2025
"""

from pydantic import BaseModel, Field
from nn_project.base.differentiate import Differentiable
from nn_project.loss_functions.loss import BaseLoss
from nn_project.base.layer import BaseLayer
from nn_project.activations.activation import BaseActivation
from typing import Literal, Union
import numpy as np
from tqdm import tqdm
from nn_project.utils.utils import show_error

# define all available network types
NetworkType = Literal[
    "Network",
    "Reccurrent Network",
    "GAN Generator",
    "GAN Discriminator",
    "GAN Model",
]

class BaseNetwork(Differentiable, BaseModel):
    """
    Base class for all networks in the project.

    Attributes
    ----------
    network_type : NetworkType
        Type of the network, defined by NetworkType.
    is_reccurent: bool
        Flag that neural network is reccurent.
    layers : list[Union[BaseLayer, BaseActivation]]
        List of layers and functions in the network, each layer should be a Differentiable object.
    intermediate_results: dict[int, np.ndarray] = 
        Intermediate results for network backward operation.
    """
    # network specific fields
    network_type: NetworkType = Field(..., description="Type of the network")
    is_reccurent: bool = Field(..., description="Flag that is network is reccurent and requires sequences.")

    # list of layers in the network
    layers: list[Union[BaseLayer, BaseActivation]] = Field(
        ..., 
        description="List of layers in the network"
    )
    intermediate_results: dict[int, np.ndarray] = Field(
        default=dict(), 
        description="Intermediate results for network backward operation."
    )

    # flag that network can transfer gradients
    __is_transferable: bool = False

    class Config:
        arbitrary_types_allowed = True

    @property
    def is_training(self) -> bool:
        """Returns whether the layer is in training mode."""
        return self.is_training

    @is_training.setter
    def is_training(self, value: bool):
        """Set network in the training mode."""
        # set the value
        self._is_training = value

        # clear the intermediate results
        self.intermediate_results = dict()
        
        # once network is in training mode, it is also transferable
        if value:
            self._is_transferable = True

        # set the value for all layers
        for layer in self.layers:
            layer.is_training = value


    @property
    def is_transferable(self) -> bool:
        """Flag indicating whether the network can transfer gradients without layer updates."""
        return self.__is_transferable

    @is_transferable.setter
    def is_transferable(self, value: bool):
        """Set the network to be able to transfer gradients without layer updates."""
        self.__is_transferable = value
        if not value:
            self.intermediate_results = dict()


    def forward(self, x: np.ndarray, *args, **kwargs) -> np.ndarray: 
        """Run all the layers of the network."""
        # store inputs
        if self.is_transferable:
            self.intermediate_results = dict()

        # calculate keys and initialize result container
        keys = list(range(len(self.layers)))
        result = np.copy(x)

        # run all the inputs
        for key in keys:
            # save the input if required
            if self.is_transferable:
                self.intermediate_results[key] = np.copy(result)
            
            # pass data through the layer
            result = self.layers[key](x=result)
        
        return result
    

    def backward(self, sensitivity: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Run backpropagatoin process."""
        # only possible when differentiable
        assert self.is_transferable, "Switch is_transferable parameter to use backward function."
        assert len(self.intermediate_results) > 0, "Network was not used."

        # calculate keys and initialize result container
        keys = list(range(len(self.layers)))
        result = np.copy(sensitivity)

         # run backpropagation
        for key in keys[::-1]:
            # propagate back
            sensitivity = self.layers[key].backward(
                x=self.intermediate_results[key],
                sensitivity=sensitivity,
            )
        
        # clear the input values to not store them more than needed
        self.intermediate_results = dict()
        
        return result

    
    def __call__(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """Run the network."""
        return self.forward(x, *args, **kwargs)


    def _run_learning(
        self, 
        x: np.ndarray, 
        y: np.ndarray, 
        loss_function: BaseLoss, 
        *args, 
        **kwargs
    ) -> float:
        """
        Abstract method to run learning on the network.  
        Should be implemented by subclasses.

        Paraters
        ---------
        x : np.ndarray
            Input data for the network.
        y : np.ndarray
            Target output data for the network.
        loss_function: BaseLoss
            Loss function to optimize.
        
        Returns
        -------
        float
            The error calculated during the learning process.
        """
        raise NotImplementedError("Method is not implemented in the base network class.")


    def fit(
        self, 
        x: np.ndarray, 
        y: np.ndarray,
        loss_function: BaseLoss,
        n_epochs: int = 5, 
        batch_size: int = 250,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        """
        Abstract method to fit the network to the data.
        Should be implemented by subclasses.

        Parameters
        ----------
        x: np.ndarray
            Input data for the network.
        y: np.ndarray
            Target output data for the network.
        loss_function: BaseLoss
            Loss function to optimize.
        n_epochs: int, optional
            Number of epochs to train the network, by default 5.
        batch_size: int, optional
            Size of the batches for training, by default 250.
        verbose: bool = False
            Flag to show the progress of training
        """
        # create a dict to store the leraning progress
        error_rate: dict[int, float] = dict()
        
        # process data in several epochs
        for epoch in tqdm(iterable=list(range(n_epochs)), desc="Epoch"):
            # error cumulative value
            error = 0.0
            
            # amout of steps
            n_steps = x.shape[0] // batch_size + ((x.shape[0] % batch_size) > 0)

            # processing steps
            for i in tqdm(iterable=list(range(n_steps)), desc="Training"):
                # identify indexes
                idx_from = i * batch_size
                idx_to = min(x.shape[0], (i + 1) * batch_size)

                # select data
                x_check = x[idx_from:idx_to].copy()
                y_check = y[idx_from:idx_to].copy()
                
                # run learning iteration
                error += self._run_learning(x_check, y_check, loss_function=loss_function)
                
            # normalize error
            error_rate[epoch + 1] = error / n_steps

        if verbose:
            show_error(error_history=error_rate)
    

    def stochastic_optimize(
        self, 
        x: np.ndarray, 
        y: np.ndarray,
        loss_function: BaseLoss,
        n_rounds: int = 1000, 
        batch_size: int = 250,
        verbose: bool = False,
        *args,
        **kwargs,
    ):
        """
        Abstract method to fit the network using stochastic gradient descent.
        Should be implemented by subclasses.

        Parameters
        ----------
        x: np.ndarray
            Input data for the network.
        y: np.ndarray
            Target output data for the network.
        loss_function: BaseLoss
            Loss function to optimize.
        n_rounds: int, optional
            Number of rounds for stochastic learning, by default 1000
        batch_size: int, optional
            Size of the batches for training, by default 250
        verbose: bool = False
            Flag to show the progress of training
        """
        # create a dict to store the leraning progress
        error_rate: dict[int, float] = dict()

        # define index range
        index_range = np.arange(x.shape[0])

        # process all rounds
        for i in tqdm(iterable=list(range(n_rounds)), desc="Learning progress"):
            # select indexes
            indexes = np.random.choice(index_range, size=batch_size, replace=False)
            
            # select data
            x_check = x[indexes].copy()
            y_check = y[indexes].copy()
            
            # run learning step
            error_rate[i] = self._run_learning(x=x_check, y=y_check, loss_function=loss_function)

        if verbose:
            show_error(error_history=error_rate)


    def to_json(self) -> str:
        raise NotImplementedError("Method is not implemented in the base network class.")


    def describe(self):
        raise NotImplementedError("Method is not implemented in the base network class.")
