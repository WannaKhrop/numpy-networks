"""
Module contains implementation for the simple multilayer neural network.

Author: Ivan Khrop
Date: 24.08.2025
"""

import numpy as np
from nn_project.loss_functions.loss import BaseLoss
from nn_project.base.network import BaseNetwork, NetworkType
from nn_project.base.layer import BaseLayer
from pydantic import Field

class Network(BaseNetwork):
    """Class implementation for a multilayer neural network."""

    network_type: NetworkType = Field(default="Network", description="Type of the network", frozen=True)
    is_reccurent: bool = Field(default=False, description="Flag that is network is reccurent and requires sequences.", frozen=True)


    def model_post_init(self, __context):
        # ensure parent hook is called
        super().model_post_init(__context)

        # check that there are no reccurent layers
        for layer in self.layers:
            if issubclass(type(layer), BaseLayer) and layer.is_reccurent:
                raise ValueError("This type of network does not allow reccurent layers.")

     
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
        x: np.ndarray
            Input data for the network.
        y: np.ndarray
            Target output data for the network.
        loss_function: BaseLoss
            Loss function to optimize.
        
        Returns
        -------
        float
            The error calculated during the learning process.
        """
        # calculate keys 
        keys = list(range(len(self.layers)))

        # run all the layers and store all the input information
        inputs: dict[int, np.ndarray] = dict()
        predict: np.ndarray = np.copy(x)

        # run all the inputs
        for key in keys:
            # save the input
            inputs[key] = np.copy(predict)
            
            # pass data through the layer
            predict = self.layers[key](x=predict)

        # now calculate the error using loss function
        error_value = loss_function(predict=predict, target=y)

        # calculate sensetivity values
        sensitivities: dict[int, np.ndarray] = dict()
        sensitivity = loss_function.backward(predict=predict, target=y)


        # run backpropagation
        for key in keys[::-1]:
            # save sensitivity
            sensitivities[key] = np.copy(sensitivity)

            # propagate back
            sensitivity = self.layers[key].backward(
                x=inputs[key],
                sensitivity=sensitivity,
            )
        
        # now update parameters for each layer
        for key in keys:
            # update parameters for layers (not activations)
            self.layers[key].update(
                sensitivity=sensitivities[key],
                x=inputs[key],
                lr=1e-3,
            )

        return error_value
